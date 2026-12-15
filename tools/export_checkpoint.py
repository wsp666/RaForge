"""Convert a Lightning checkpoint with the installed RaForge CLI."""

import sys

from raforge.cli import main as cli_main
from raforge.cli.bundles import export_checkpoint as export_checkpoint


def main() -> None:
    cli_main(["export", *sys.argv[1:]])


if __name__ == "__main__":
    main()
