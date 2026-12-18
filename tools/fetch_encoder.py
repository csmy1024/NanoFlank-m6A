"""Fetch and verify a pinned external dependency outside the repository."""
import argparse
import hashlib
from pathlib import Path
from huggingface_hub import hf_hub_download

REV = "35bceaf6bae841d407d27e74e1ce2afe11f0bda6"
FILES = {
    "config.json": "64f28679716fa86287a2717578cdba03cbbab51573d039de84ca9ca1d2bf2a79",
    "pytorch_model.bin": "4833ca3207d1908a86acffc84d6435379ab65c8da8f1790065c3c683bdacef3b",
    "bert_layers.py": "fb4357742ac6e1d3a452c92c1c4d39be943300c641bf52447ddc30af7e65e505",
    "bert_padding.py": "dfedc39b52d900b8ad74d8ea7f145bfda0ae35523d3192389656869813f6dee7",
    "configuration_bert.py": "d030166bd279ca81e9d2304eaff9419171f2f8c69ab419e7cd37873b72f47a22",
    "flash_attn_triton.py": "568d1ac3beca0b5e1df528a1f136aa19b6489a616fcf3784f33336a50bb1de81",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    dest = parser.parse_args().target.absolute()
    if dest.name != "birna_bert" or Path(__file__).resolve().parents[1] in dest.resolve().parents:
        parser.error("Choose a new directory named birna_bert outside this repository")
    dest.mkdir(parents=True, exist_ok=False)
    for name, expected in FILES.items():
        path = Path(hf_hub_download("buetnlpbio/birna-bert", name, revision=REV, local_dir=dest))
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Unexpected content: {name}")
    (dest / "__init__.py").touch()
    print("External encoder files verified.")


if __name__ == "__main__":
    main()
