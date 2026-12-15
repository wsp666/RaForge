"""Fine-tune a RaForge sensor bundle on paired, preprocessed NumPy arrays."""

import argparse

from raforge.training.cli import add_finetune_arguments, run_finetune


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_finetune_arguments(parser)
    try:
        run_finetune(parser.parse_args())
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
