"""Animate the actual intermediate diffusion states of a released RaForge bundle."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import torch
from compare_sensors import example_window
from PIL import Image

from raforge import RaForgePipeline
from raforge.inference import prepare_inputs
from raforge.sensors import get_sensor_profile

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def render(bundle: Path, output: Path, device: str) -> None:
    pipe = RaForgePipeline.from_pretrained(bundle).to(device)
    profile = get_sensor_profile(pipe.sensor)
    cfg = pipe.model.config
    input_batch = prepare_inputs(
        example_window(),
        window_size=cfg.window_size,
        sample_size=cfg.sample_size,
        invalid_range_rows=cfg.invalid_range_rows,
        device=device,
    )
    steps = cfg.num_inference_steps
    result = pipe.model.sample(
        input_batch.lidar,
        valid_range_mask=input_batch.valid_range_mask,
        num_inference_steps=steps,
        seed=0,
        return_denoising_steps=True,
    )
    states = [((s[0, 0] + 1) / 2).clamp(0, 1) for s in result["denoising_steps"]]
    states.append(result["ra_intensity"][0])
    grids = [input_batch.lidar[0, -1], result["sinc_control"][0], states[0], states[-1]]
    lo = cfg.invalid_range_rows
    h, w = profile.grid_size
    fig = plt.figure(figsize=(12, 4.18), dpi=100, facecolor="#101820")
    positions = [0.055, 0.291, 0.527, 0.763]
    names = [
        "LiDAR occupancy",
        "Lifted echo prior",
        "Reverse trajectory",
        "Radar spectrum",
    ]
    images = []
    for i, (x, name, grid) in enumerate(zip(positions, names, grids)):
        ax = fig.add_axes([x, 0.195, 0.198, 0.515])
        ax.set_title(name, loc="left", color="#f2f6f8", fontsize=12, pad=10)
        image = ax.imshow(
            grid[lo:].cpu(),
            origin="lower",
            vmin=0,
            vmax=1,
            interpolation="nearest",
            extent=(-0.5, w - 0.5, lo - 0.5, h - 0.5),
            cmap="bone" if i == 0 else "magma",
        )
        images.append(image)
        ax.set_xticks([0, w // 2, w - 1])
        ax.set_yticks([lo, h // 2, h - 1] if i == 0 else [])
        ax.tick_params(colors="#a6bbc6", labelsize=8, width=0.6, length=2)
        for spine in ax.spines.values():
            spine.set_color("#52636b")
        if i == 0:
            ax.set_ylabel("Range bin", color="#bfcdd3", fontsize=9)
        ax.set_xlabel("Azimuth bin", color="#bfcdd3", fontsize=9)
    names_by_sensor = {"kradar": "K-Radar", "radelft": "RaDelft"}
    fig.text(
        0.055,
        0.905,
        f"{names_by_sensor[pipe.sensor]}   /   {profile.radar}",
        color="#7fdfd1",
        fontsize=11,
    )
    fig.text(
        0.055,
        0.795,
        "From temporal LiDAR to a radar spectrum",
        color="#f5f9fa",
        fontsize=23,
        weight="bold",
    )
    counter = fig.text(
        0.955, 0.825, "", ha="right", color="#7fdfd1", family="monospace", fontsize=11
    )
    bar = fig.colorbar(
        images[-1],
        cax=fig.add_axes([0.763, 0.072, 0.13, 0.012]),
        orientation="horizontal",
        ticks=[0, 1],
    )
    bar.ax.tick_params(colors="#c6d4da", labelsize=8, length=0, pad=3)
    bar.outline.set_visible(False)
    fig.text(
        0.055,
        0.062,
        "Synthetic LiDAR window  ·  fixed seed 0",
        color="#a6bbc6",
        fontsize=10,
    )
    fig.text(
        0.744,
        0.062,
        "Relative radar intensity",
        ha="right",
        color="#c6d4da",
        fontsize=9,
    )

    frames = []
    for i, state in enumerate(states):
        images[2].set_data(state[lo:].cpu())
        counter.set_text(f"Denoiser evaluations   {i:02d} / {steps}")
        fig.canvas.draw()
        frames.append(
            Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        )
    plt.close(fig)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Quantize against one observed frame so the static background and labels
    # keep the same colors throughout the animation.
    palette = frames[0].quantize(colors=256, dither=0)
    frames = [frame.quantize(palette=palette, dither=0) for frame in frames]
    frames[0].save(
        output,
        save_all=True,
        append_images=frames[1:],
        loop=0,
        duration=[1100] + [190] * (len(frames) - 2) + [1800],
        optimize=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("hub/kradar"))
    parser.add_argument(
        "--output", type=Path, default=Path("assets/echo-formation.gif")
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    render(args.model, args.output, args.device)
