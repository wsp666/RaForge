"""Write artificial, paired LiDAR windows and radar targets for a local CLI walkthrough.

Labels are Gaussian spots centered on the current reflectors. These mathematical
fixtures exercise the array pipeline without downloading either radar dataset.
"""

import argparse
from pathlib import Path

import numpy as np


def artificial_pair(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Create a two-frame occupancy window and an aligned last-frame target."""
    lidar = np.zeros((2, 128, 128), dtype=np.float32)
    # Keep every reflector far enough from the boundary for a 31-bin profile.
    centers = rng.integers((36, 23), (99, 106), size=(5, 2))
    previous = centers + rng.integers(-2, 3, size=centers.shape)
    lidar[0, previous[:, 0], previous[:, 1]] = 1
    lidar[1, centers[:, 0], centers[:, 1]] = 1

    r, a = np.ogrid[:128, :128]
    target = np.zeros((128, 128), dtype=np.float32)
    for row, col in centers:
        kernel = np.exp(-0.5 * (((r - row) / 1.5) ** 2 + ((a - col) / 3.0) ** 2))
        target += rng.uniform(0.5, 1.0) * kernel
    target[:6] = 0
    target /= target.max()
    return lidar, target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="Directory for the six .npy arrays"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    splits = {"train": 4, "val": 2, "eval": 2}
    for (split, count), seed in zip(
        splits.items(), np.random.SeedSequence(17).spawn(len(splits))
    ):
        rng = np.random.default_rng(seed)
        lidar, targets = zip(*(artificial_pair(rng) for _ in range(count)))
        np.save(args.output / f"{split}_lidar.npy", np.stack(lidar), allow_pickle=False)
        np.save(
            args.output / f"{split}_targets.npy", np.stack(targets), allow_pickle=False
        )
        print(f"{split}: wrote {count} artificial input/target pairs to {args.output}")


if __name__ == "__main__":
    main()
