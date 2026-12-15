"""Command dispatcher for sensor preparation, bundles, training and evaluation."""

from __future__ import annotations

import argparse

from . import bundles, evaluate, grids, predict


def main(argv: list[str] | None = None) -> None:
    from raforge.training.cli import add_finetune_arguments, run_finetune
    from raforge.training.scratch_cli import add_train_arguments, run_train

    parser = argparse.ArgumentParser(
        prog="raforge", description="LiDAR-to-radar spectrum synthesis"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    sensors = commands.add_parser("sensors", help="List installed radar grid profiles")
    sensors.set_defaults(run=grids.list_sensors)
    for name, help_text, configure, run in (
        (
            "prepare",
            "Prepare a sensor-aligned RA grid",
            grids.configure_prepare,
            grids.run_prepare,
        ),
        (
            "inspect",
            "Inspect a local or Hub sensor bundle",
            bundles.configure_inspect,
            bundles.run_inspect,
        ),
        (
            "export",
            "Convert a Lightning checkpoint to a RaForge sensor bundle",
            bundles.configure_export,
            bundles.run_export,
        ),
        (
            "predict",
            "Generate last-frame radar intensities",
            predict.configure,
            predict.run,
        ),
        (
            "train",
            "Train a sensor model from scratch or resume a saved training run",
            add_train_arguments,
            run_train,
        ),
        (
            "finetune",
            "Fine-tune a sensor model on paired arrays",
            add_finetune_arguments,
            run_finetune,
        ),
        (
            "evaluate",
            "Compute per-scene radar fidelity scores",
            evaluate.configure,
            evaluate.run,
        ),
    ):
        subparser = commands.add_parser(name, help=help_text)
        configure(subparser)
        subparser.set_defaults(run=run)

    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
