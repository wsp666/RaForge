"""Bundle inspection and Hub selection options shared with inference."""

import json
from argparse import ArgumentParser, Namespace
from pathlib import Path


def model_arguments(parser: ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        required=True,
        help="Local sensor bundle, collection, or Hub repository ID",
    )
    parser.add_argument("--sensor", help="Sensor subdirectory in a collection")
    parser.add_argument("--revision", help="Hub commit, branch or tag")
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Use local files or the Hub cache",
    )


def configure_inspect(parser: ArgumentParser) -> None:
    model_arguments(parser)
    parser.add_argument(
        "--verify-weights",
        action="store_true",
        help="Read and verify the model.safetensors SHA-256 digest",
    )


def run_inspect(args: Namespace) -> None:
    from raforge.io import inspect_bundle

    config = inspect_bundle(
        args.model,
        sensor=args.sensor,
        revision=args.revision,
        local_files_only=args.local_files_only,
        verify_weights=args.verify_weights,
    )
    print(json.dumps(config.to_dict(), indent=2))


def configure_export(parser: ArgumentParser) -> None:
    parser.add_argument(
        "checkpoint",
        type=Path,
        help="Lightning .ckpt with its RaForge training configuration",
    )
    parser.add_argument(
        "output", type=Path, help="Destination for config.json and model.safetensors"
    )


def export_checkpoint(checkpoint: Path, output: Path) -> None:
    from raforge.io import export_lightning_checkpoint

    manifest = export_lightning_checkpoint(checkpoint, output)
    print(
        f"{manifest.sensor}: exported to {output} (SHA-256 {manifest.weights_sha256})"
    )


def run_export(args: Namespace) -> None:
    export_checkpoint(args.checkpoint, args.output)
