"""Discover sensor profiles and prepare grids using the selected geometry."""

from argparse import ArgumentParser, Namespace
from pathlib import Path

from ._arrays import load_array, validate_output, write_array


def list_sensors(args: Namespace) -> None:
    from raforge.sensors import get_sensor_profile, list_sensor_profiles

    for key in list_sensor_profiles():
        p = get_sensor_profile(key)
        print(f"{key}\t{p.radar}\t{p.grid_size[0]}x{p.grid_size[1]}\t{p.resampling}")


def configure_prepare(parser: ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--sensor", help="An installed sensor preset (see raforge sensors)"
    )
    group.add_argument(
        "--profile", type=Path, help="Path to a custom sensor profile JSON"
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help=".npy ending in native (range, azimuth) axes",
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="Destination normalized .npy"
    )


def run_prepare(args: Namespace) -> None:
    from raforge.sensors import SensorProfile, prepare_ra_grid

    validate_output(args.output, args.input)
    profile = SensorProfile.from_file(args.profile) if args.profile else args.sensor
    grid = prepare_ra_grid(load_array(args.input), sensor=profile)
    write_array(grid.numpy(), args.output)
    print(f"Saved {tuple(grid.shape)} normalized RA bins to {args.output}")
