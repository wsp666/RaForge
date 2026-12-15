"""Generate the README figure from the two local bundles and a synthetic LiDAR window."""

import argparse
from pathlib import Path

import numpy as np
import torch

from raforge import RaForgePipeline


def example_window():
    """Construct two sparse occupancy frames in range–azimuth coordinates."""
    rng = np.random.default_rng(17)
    frames = np.zeros((2, 128, 128), dtype=np.float32)
    for t, frame in enumerate(frames):
        # Paired roadside returns and three compact groups of reflectors.
        ranges = np.arange(23, 111, 2)
        left = (50 - 560 / ranges).astype(int)
        right = (76 + 720 / ranges).astype(int)
        frame[ranges, left] = 0.7
        frame[ranges, right] = 0.8
        for r, a in [(35 + t, 55 + t), (60 - t, 71), (87, 60 - t)]:
            rr = r + rng.integers(-2, 3, size=14)
            aa = a + rng.integers(-3, 4, size=14)
            frame[rr, aa] = 1.0
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("hub"))
    parser.add_argument("--output", type=Path, default=Path("comparison.png"))
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    lidar = example_window()
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.6), constrained_layout=True)
    panels = [("LiDAR occupancy", lidar[-1])]
    for key, title in [("kradar", "K-Radar"), ("radelft", "RaDelft")]:
        pipe = RaForgePipeline.from_pretrained(args.models, sensor=key).to(args.device)
        radar = pipe(lidar, num_inference_steps=16, seed=0)[0].cpu().numpy()
        panels.append((title, radar))
        del pipe

    for ax, (title, grid) in zip(axes, panels):
        # Both checkpoints exclude the first six range bins from evaluation.
        image = ax.imshow(
            grid[6:],
            origin="lower",
            cmap="magma",
            norm=Normalize(0, 1),
            interpolation="nearest",
            extent=(-0.5, 127.5, 5.5, 127.5),
        )
        ax.set_title(title)
        ax.set_xlabel("Azimuth bin")
        ax.set_xticks([0, 32, 64, 96, 127])
        ax.set_yticks([16, 48, 80, 112])
    axes[0].set_ylabel("Range bin")
    fig.colorbar(image, ax=axes[1:], shrink=0.7, label="Relative intensity")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
