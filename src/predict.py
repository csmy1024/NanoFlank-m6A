"""Score preprocessed, transcript-oriented windows without labels."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from cfr_model import CFRSequenceSignalModel

ROOT = Path(__file__).resolve().parents[1]
ENCODER = {
    "pytorch_model.bin": "4833ca3207d1908a86acffc84d6435379ab65c8da8f1790065c3c683bdacef3b",
    "bert_layers.py": "fb4357742ac6e1d3a452c92c1c4d39be943300c641bf52447ddc30af7e65e505",
    "bert_padding.py": "dfedc39b52d900b8ad74d8ea7f145bfda0ae35523d3192389656869813f6dee7",
    "configuration_bert.py": "d030166bd279ca81e9d2304eaff9419171f2f8c69ab419e7cd37873b72f47a22",
    "flash_attn_triton.py": "568d1ac3beca0b5e1df528a1f136aa19b6489a616fcf3784f33336a50bb1de81",
}
LOCAL = {
    "nanoflank_non_birna.safetensors": "bf8ec602af5324bd5eca0908cff2a0ac16e5f810f7a5ca76fbfad6369f9f3bf6",
    "stat_mean.npy": "7760e731e17183dbec9996001ff731fc3772df20fe1a749295621fec5d1967b9",
    "stat_std.npy": "629c8f2b3422088387de9f993e6e2346dfa2c9345a0d203a46dd2d7cfd22aea5",
}


def verify(folder, mapping):
    for name, expected in mapping.items():
        digest = hashlib.sha256()
        with (folder / name).open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Unexpected file content: {name}")


def load_model(birna_dir, device):
    folder = Path(birna_dir).absolute()
    if folder.name != "birna_bert" or (folder / "__init__.py").read_bytes():
        raise ValueError("Use a birna_bert folder with an empty __init__.py")
    if (folder / "model.safetensors").exists():
        raise ValueError("Use a clean directory with the pinned pytorch_model.bin")
    try:
        verify(folder, {"config.json": "64f28679716fa86287a2717578cdba03cbbab51573d039de84ca9ca1d2bf2a79"})
    except ValueError:
        # The equivalent local config uses unqualified auto_map entries.
        verify(folder, {"config.json": "64fe7400361d431fe5667a22b1745b1e0565ec9ad7c7957661bfd01e1e5e725c"})
    verify(folder, ENCODER)
    verify(ROOT / "model", LOCAL)
    model = CFRSequenceSignalModel(
        seq_encoder="birna", model_dir=str(folder), code_parent=str(folder.parent),
        mix_last_n=1, unfreeze_last_n=0, birna_train_mode="eval", init_seed=42)
    original = torch.load(folder / "pytorch_model.bin", map_location="cpu", weights_only=True)
    frozen = {"birna." + k[5:]: v for k, v in original.items() if k.startswith("bert.")}
    own = load_file(str(ROOT / "model/nanoflank_non_birna.safetensors"))
    if len(frozen) != 136 or len(own) != 58 or any(k.startswith("birna.") for k in own):
        raise ValueError("Unexpected backbone or project state")
    state = {**frozen, **own}
    expected = model.state_dict()
    if state.keys() != expected.keys() or own["base_to_token"].tolist() != [5, 6, 7, 8]:
        raise ValueError("Incorrect state keys or nucleotide mapping")
    for k, x in state.items():
        if x.shape != expected[k].shape or x.dtype != expected[k].dtype:
            raise ValueError(f"Shape/dtype mismatch: {k}")
        if k in frozen and not torch.equal(x, expected[k]):
            raise ValueError(f"Backbone load mismatch: {k}")
    model.load_state_dict(state, strict=True)
    return model.requires_grad_(False).eval().to(device)


def batches(folder, size):
    if size < 1:
        raise ValueError("Batch size must be positive")
    names = ("X_seq", "X_stat", "X_bse", "loss_mask")
    arrays = [np.load(folder / (n+".npy"), mmap_mode="r", allow_pickle=False) for n in names]
    count = len(arrays[0])
    for n, x, tail in zip(names, arrays, [(101, 4), (101, 8), (101, 4), (101,)]):
        if x.shape != (count, *tail) or x.dtype.kind not in "biuf":
            raise ValueError(f"Invalid array: {n}")
    mean, std = [np.load(ROOT / "model" / ("stat_"+k+".npy"), allow_pickle=False)
                 for k in ("mean", "std")]
    for start in range(0, count, size):
        seq, stat, bse, mask = [np.array(x[start:start+size], copy=True) for x in arrays]
        if not np.isin(seq, [0, 1]).all() or not (seq.sum(-1) == 1).all():
            raise ValueError("Expected one-hot A, C, G, T")
        if not np.isin(mask, [0, 1]).all() or (mask > seq[:, :, 0]).any():
            raise ValueError("Expected binary candidate flags at A positions only")
        signal = np.concatenate([(stat.astype(np.float32)-mean)/std, bse.astype(np.float32)], axis=-1)
        if not np.isfinite(signal).all():
            raise ValueError("Nonfinite signal")
        yield start, torch.tensor(seq, dtype=torch.float32), torch.from_numpy(signal), torch.tensor(mask, dtype=torch.bool)


@torch.no_grad()
def score(model, folder, device, size):
    model.eval()
    for start, seq, signal, mask in batches(folder, size):
        if not mask.any():
            continue
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, _, _ = model(seq.to(device), signal.to(device), mask.to(device))
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite model output")
        probs = torch.sigmoid(logits.float()).cpu()
        for row, pos in mask.nonzero().tolist():
            yield start + row, pos, float(probs[row, pos])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--birna-dir", required=True, type=Path)
    p.add_argument("--input-dir", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = p.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        p.error("Use a CUDA device with BF16 support or select cpu")
    model = load_model(args.birna_dir, device)
    with args.output.open("x", encoding="utf8", newline="") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(["window_idx", "token_offset", "y_prob"])
        writer.writerows(score(model, args.input_dir, device, args.batch_size))


if __name__ == "__main__":
    main()
