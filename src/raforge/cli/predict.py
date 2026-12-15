"""Generate a last-frame radar spectrum from a normalized LiDAR window or batch."""

from __future__ import annotations

import tempfile
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import TYPE_CHECKING

from ._arrays import load_array, validate_output, write_array
from .bundles import model_arguments

if TYPE_CHECKING:
    import numpy as np
    import torch

    from raforge.inference import RaForgePipeline


def configure(parser: ArgumentParser) -> None:
    model_arguments(parser)
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Normalized LiDAR .npy, (T,H,W) or (B,T,H,W)",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Destination .npy with shape (B,H,W)"
    )
    parser.add_argument(
        "--mask", type=Path, help="Optional boolean valid-range mask .npy"
    )
    parser.add_argument(
        "--flow", type=Path, help="Pairwise flow for an external-flow model"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        help="Stream this many windows per prediction batch (default: process the input together)",
    )
    parser.add_argument(
        "--steps", type=int, help="Denoiser evaluations (default from the bundle)"
    )
    parser.add_argument(
        "--seed", type=int, help="Sampling seed (default from the bundle)"
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="PyTorch device, or auto for CUDA when available",
    )


def _predict_batches(
    pipeline: RaForgePipeline,
    lidar: np.ndarray,
    mask: np.ndarray | None,
    flow: np.ndarray | None,
    output: Path,
    *,
    batch_size: int,
    generator: torch.Generator,
    steps: int | None,
) -> tuple[int, ...]:
    """Generate an ordered, memory-mapped output and publish it after the final batch."""
    import numpy as np

    if not lidar.size:
        raise ValueError("Expected a nonempty LiDAR batch (B,T,H,W)")
    total, _, height, width = lidar.shape
    has_batch_mask = mask is not None and mask.ndim != 2
    if has_batch_mask and (mask.ndim not in (3, 4) or len(mask) != total):
        raise ValueError("A batch mask must be (H,W), (B,H,W), (B,1,H,W) or (B,T,H,W)")
    if flow is not None and (flow.ndim != 5 or len(flow) != total):
        raise ValueError("A batch flow array must have shape (B,T-1,2,H,W)")

    shape = (total, height, width)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "prediction.npy"
        result = np.lib.format.open_memmap(
            staged, mode="w+", dtype=np.float32, shape=shape
        )
        try:
            for start in range(0, total, batch_size):
                group = slice(start, min(start + batch_size, total))
                batch = pipeline(
                    lidar[group],
                    valid_range_mask=mask[group] if has_batch_mask else mask,
                    lidar_flow=flow[group] if flow is not None else None,
                    generator=generator,
                    num_inference_steps=steps,
                )
                result[group] = batch.float().cpu().numpy()
            result.flush()
        finally:
            del result  # Release the mapping before rename or exception cleanup.
        staged.replace(output)
    return shape


def run(args: Namespace) -> None:
    import torch

    from raforge.inference import RaForgePipeline

    validate_output(args.output, args.input, args.mask, args.flow)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    stream = args.batch_size is not None
    if stream and args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    lidar = load_array(args.input, mmap=stream)
    mask = load_array(args.mask, mmap=stream) if args.mask else None
    flow = load_array(args.flow, mmap=stream) if args.flow else None
    pipeline = RaForgePipeline.from_pretrained(
        args.model,
        sensor=args.sensor,
        revision=args.revision,
        local_files_only=args.local_files_only,
    ).to(device)
    if stream and lidar.ndim == 4:
        seed = pipeline.model.config.seed if args.seed is None else args.seed
        generator = torch.Generator(device=device).manual_seed(seed)
        shape = _predict_batches(
            pipeline,
            lidar,
            mask,
            flow,
            args.output,
            batch_size=args.batch_size,
            generator=generator,
            steps=args.steps,
        )
    else:
        prediction = pipeline(
            lidar,
            valid_range_mask=mask,
            lidar_flow=flow,
            num_inference_steps=args.steps,
            seed=args.seed,
        )
        write_array(prediction.cpu().float().numpy(), args.output)
        shape = tuple(prediction.shape)
    print(f"Saved {shape} normalized radar intensities to {args.output}")
