"""Evaluate normalized predictions and measured targets from one scene."""

import json
from argparse import ArgumentParser, Namespace
from dataclasses import asdict
from pathlib import Path

from ._arrays import load_array


def configure(parser: ArgumentParser) -> None:
    parser.add_argument(
        "--predictions", type=Path, required=True, help="Predictions, (N,H,W) .npy"
    )
    parser.add_argument(
        "--targets", type=Path, required=True, help="Measured targets, (N,H,W) .npy"
    )
    parser.add_argument(
        "--lidar",
        type=Path,
        required=True,
        help="Aligned support, (N,H,W) or (N,T,H,W) .npy",
    )
    parser.add_argument(
        "--invalid-rows", type=int, default=6, help="Number of masked near-range rows"
    )
    parser.add_argument(
        "--batch-size", type=int, default=8, help="Frames processed at a time"
    )
    parser.add_argument(
        "--device", default="cpu", help="PyTorch device for metric computation"
    )


def run(args: Namespace) -> None:
    import numpy as np
    import torch

    from raforge.evaluation import SceneEvaluator

    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    predictions, targets, lidar = [
        load_array(p, mmap=True) for p in (args.predictions, args.targets, args.lidar)
    ]
    if predictions.ndim != 3 or predictions.shape != targets.shape:
        raise ValueError("Predictions and targets must have matching (N,H,W) shapes")
    if (
        lidar.ndim not in (3, 4)
        or lidar.shape[0] != len(targets)
        or lidar.shape[-2:] != targets.shape[-2:]
    ):
        raise ValueError(
            "LiDAR support must align with the radar frame count and spatial grid"
        )

    evaluator = SceneEvaluator(invalid_rows=args.invalid_rows)
    for start in range(0, len(targets), args.batch_size):
        batch = slice(start, start + args.batch_size)
        tensors = [
            torch.from_numpy(np.array(array[batch], copy=True)).to(args.device)
            for array in (predictions, targets, lidar)
        ]
        evaluator.update(*tensors)
    print(json.dumps(asdict(evaluator.compute()), allow_nan=False))
