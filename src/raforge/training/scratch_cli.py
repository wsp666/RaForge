"""Train or resume a sensor model from paired NumPy arrays."""

from __future__ import annotations

import argparse
from pathlib import Path

from .cli import add_paired_array_arguments


def add_train_arguments(parser: argparse.ArgumentParser) -> None:
    """Register recipe selection, paired data and run controls."""
    parser.add_argument(
        "--recipe",
        help="Sensor recipe name or JSON path (restored from a checkpoint on resume)",
    )
    add_paired_array_arguments(parser)
    parser.set_defaults(device=None)
    parser.add_argument(
        "--resume",
        nargs="?",
        const="",
        metavar="CHECKPOINT",
        help="Continue from a best.pt or last.pt file. With no path, use the run's last.pt",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        help="Directory for training snapshots (default: <output>.checkpoints, or the resume file's directory)",
    )
    parser.add_argument(
        "--save-every-steps",
        type=int,
        help="Also refresh last.pt every N successful optimizer updates within an epoch",
    )
    parser.add_argument(
        "--val-lidar", type=Path, help="Independent validation LiDAR windows .npy"
    )
    parser.add_argument(
        "--val-targets", type=Path, help="Aligned validation radar targets .npy"
    )
    parser.add_argument("--epochs", type=int, help="Override the recipe epoch limit")
    parser.add_argument(
        "--max-steps", type=int, help="Stop after this many optimizer updates"
    )
    parser.add_argument(
        "--batch-size", type=int, help="Override training pairs per process and batch"
    )
    parser.add_argument(
        "--num-workers", type=int, help="DataLoader workers per process"
    )
    parser.add_argument("--seed", type=int, help="Override the recipe training seed")
    parser.add_argument(
        "--precision",
        choices=("32-true", "16-mixed", "bf16-mixed"),
        help="Override training precision",
    )


def run_train(args: argparse.Namespace) -> None:
    """Build the training and validation loaders, train and save a sensor bundle."""
    from inspect import signature

    from torch.utils.data import DataLoader

    from ..model import RaForgeModel
    from ..recipes import TrainingRecipe, load_recipe
    from .checkpoints import inspect_checkpoint
    from .data import PairedSpectra
    from .distributed import DistributedContext
    from .run_output import preflight_output, publish_output
    from .scratch import (
        ScratchEpochResult,
        _checkpoint_writer,
        _train_from_scratch_locked,
        resolve_precision,
    )

    if (args.val_lidar is None) != (args.val_targets is None):
        raise ValueError("Provide both --val-lidar and --val-targets")
    if args.save_every_steps is not None and args.save_every_steps < 1:
        raise ValueError("--save-every-steps must be positive")

    explicit_resume = Path(args.resume).expanduser() if args.resume else None
    checkpoint_dir = args.checkpoint_dir or (
        explicit_resume.parent
        if explicit_resume is not None
        else args.output.with_name(args.output.name + ".checkpoints")
    )
    resume = explicit_resume or (
        checkpoint_dir / "last.pt" if args.resume is not None else None
    )
    if checkpoint_dir.resolve().is_relative_to(args.output.resolve()):
        raise ValueError(
            "Keep the checkpoint directory outside the exported inference bundle"
        )

    saved = inspect_checkpoint(resume) if resume is not None else None
    signature_data = saved["signature"] if saved else {}
    if args.recipe:
        recipe = load_recipe(args.recipe)
    elif saved:
        recipe = TrainingRecipe.from_dict(signature_data["recipe"])
    else:
        raise ValueError("Specify --recipe to start a new training run")

    if saved:
        inherited = {
            "epochs": saved["progress"]["epochs"],
            "max_steps": saved["progress"]["max_steps"],
            "seed": signature_data["seed"],
            "precision": signature_data["precision"],
            "device": signature_data["device_type"],
            "output_sensor": signature_data["sensor"],
            "batch_size": signature_data["train_loader"]["batch_size"],
            "num_workers": signature_data["train_loader"]["num_workers"],
        }
        for name, value in inherited.items():
            if getattr(args, name) is None:
                setattr(args, name, value)
    settings = recipe.training
    # Custom recipes may omit constructor arguments that use model defaults.
    arguments = signature(RaForgeModel).bind(**recipe.model_config)
    arguments.apply_defaults()
    model = arguments.arguments
    batch_size = settings.batch_size if args.batch_size is None else args.batch_size
    workers = settings.num_workers if args.num_workers is None else args.num_workers
    if batch_size < 1 or workers < 0:
        raise ValueError(
            "Expected a positive --batch-size and nonnegative --num-workers"
        )
    seed = settings.seed if args.seed is None else args.seed

    with (
        DistributedContext.from_environment(args.device or "auto") as context,
        _checkpoint_writer(context, checkpoint_dir, resume) as metadata,
    ):
        if metadata != (saved or {}):
            raise ValueError(
                "The resume checkpoint changed while opening the run; retry the command"
            )
        context.run_on_main(
            lambda: preflight_output(args.output, metadata.get("run_id"))
        )

        def make_loader(lidar: Path, targets: Path, *, training: bool) -> DataLoader:
            data = PairedSpectra(
                lidar,
                targets,
                model["window_size"],
                model["sample_size"],
                model["invalid_range_rows"],
            )
            sampler = context.sampler(
                data, shuffle=training, seed=seed, evaluation=not training
            )
            return DataLoader(
                data,
                batch_size=batch_size,
                num_workers=workers,
                shuffle=training and sampler is None,
                sampler=sampler,
                pin_memory=context.device.type == "cuda",
            )

        loader = make_loader(args.lidar, args.targets, training=True)
        validation = (
            make_loader(args.val_lidar, args.val_targets, training=False)
            if args.val_lidar is not None
            else None
        )
        precision = resolve_precision(
            args.precision, settings.precision, context.device
        )
        if context.is_main:
            print(
                f"{'Resuming training' if saved else 'Training from scratch'}  sensor={args.output_sensor or recipe.sensor}  world_size={context.world_size}  "
                f"batch_size_per_process={batch_size}  precision={precision}  seed={seed}",
                flush=True,
            )

        def print_epoch(result: ScratchEpochResult) -> None:
            val = (
                f"  val_loss={result.validation_loss:.6f}"
                if result.validation_loss is not None
                else ""
            )
            print(
                f"train_loss={result.mean_loss:.6f}{val}  "
                f"samples={result.samples}  lr={result.learning_rate:.3g}",
                flush=True,
            )

        pipe, _ = _train_from_scratch_locked(
            recipe,
            loader,
            validation_loader=validation,
            context=context,
            metadata=metadata,
            epochs=args.epochs,
            max_steps=args.max_steps,
            seed=seed,
            precision=precision,
            output_sensor=args.output_sensor,
            on_epoch_end=print_epoch,
            checkpoint_dir=checkpoint_dir,
            resume_from=resume,
            save_every_steps=args.save_every_steps,
        )

        def publish() -> None:
            manifest = inspect_checkpoint(checkpoint_dir / "last.pt")
            publish_output(pipe, args.output, manifest["run_id"])
            criterion = (
                "minimum validation loss" if validation is not None else "final weights"
            )
            print(f"Saved {args.output} ({criterion})")

        context.run_on_main(publish)
