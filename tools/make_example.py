"""Create four artificial windows for an interface check only."""
import argparse
from pathlib import Path
import numpy as np


def make(folder):
    folder.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(17)
    bases = rng.integers(0, 4, size=(4, 101))
    mask = np.zeros_like(bases, dtype=bool)
    mask[0, [0, 50, 100]] = True
    mask[1, [3, 60]] = True
    mask[2, 97] = True
    bases[mask] = 0
    seq = np.eye(4, dtype=np.uint8)[bases]
    values = rng.normal(size=(4, 101, 16))
    channels = [values.mean(-1), values.std(-1), np.full_like(bases, 16)]
    channels.extend(np.quantile(values, [0, .25, .5, .75, 1], axis=-1))
    bse = np.zeros_like(seq, dtype=np.float32)
    bse[..., 0] = mask
    bse[..., 3] = rng.normal(size=bases.shape)
    np.save(folder/"X_seq.npy", seq)
    np.save(folder/"X_stat.npy", np.stack(channels, axis=-1).astype(np.float32))
    np.save(folder/"X_bse.npy", bse)
    np.save(folder/"loss_mask.npy", mask)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    make(parser.parse_args().folder)
