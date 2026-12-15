"""Fine-tune a local RaForge bundle on paired NumPy arrays."""

from __future__ import annotations

import argparse
from pathlib import Path


def add_paired_array_arguments(parser: argparse.ArgumentParser) -> None:
    """Register input, output and device arguments shared by training commands."""
    parser.add_argument(
        "--lidar",
        type=Path,
        required=True,
        help="Normalized LiDAR windows .npy, (N,T,H,W)",
    )
    parser.add_argument(
        "--targets",
        type=Path,
        required=True,
        help="Aligned measured radar targets .npy, (N,H,W)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory for the trained sensor bundle",
    )
    parser.add_argument(
        "--output-sensor",
        help="Sensor identifier to store in the new bundle (default: keep the model identifier)",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="PyTorch device, or auto for CUDA when available",
    )


def add_finetune_arguments(parser: argparse.ArgumentParser) -> None:
    """Register options shared by the raforge CLI and the example script."""
    parser.add_argument(
        "--weights", type=Path, required=True, help="Local sensor bundle"
    )
    add_paired_array_arguments(parser)
    parser.add_argument(
        "--epochs",
        type=int,
        help="Maximum epochs (default: 1 when --max-steps is omitted)",
    )
    parser.add_argument(
        "--max-steps", type=int, help="Maximum optimizer steps across epochs"
    )
    parser.add_argument(
        "--batch-size", type=int, default=1, help="Training pairs per batch"
    )
    parser.add_argument("--lr", type=float, default=1e-5, help="AdamW learning rate")
    parser.add_argument(
        "--seed", type=int, default=0, help="Seed for shuffling and training noise"
    )


def run_finetune(args: argparse.Namespace) -> None:
    """Load a sensor model, optimize on the supplied pairs, and save its bundle."""
    import torch
    from torch.utils.data import DataLoader

    from ..inference import RaForgePipeline
    from .data import PairedSpectra
    from .engine import EpochResult, TrainingConfig, train

    config = TrainingConfig(
        epochs=args.epochs, max_steps=args.max_steps, learning_rate=args.lr
    )
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    pipe = RaForgePipeline.from_pretrained(args.weights)
    if args.output_sensor is not None:
        pipe = RaForgePipeline(pipe.model, sensor=args.output_sensor)
    pipe.to(device)
    model_config = pipe.model.config
    dataset = PairedSpectra(
        args.lidar,
        args.targets,
        model_config.window_size,
        model_config.sample_size,
        model_config.invalid_range_rows,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    def print_epoch(result: EpochResult) -> None:
        print(f"Mean loss {result.mean_loss:.6f}  samples={result.samples}")

    train(pipe, loader, config, on_epoch_end=print_epoch)
    pipe.save_pretrained(args.output)
    print(f"Saved fine-tuned sensor bundle to {args.output}")
