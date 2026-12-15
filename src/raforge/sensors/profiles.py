"""Geometry and preprocessing conventions for sensor-aligned range–azimuth grids."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from raforge.io import BundleConfig


@dataclass(frozen=True)
class SensorProfile:
    """Map an existing scalar RA slice to a model's training grid."""

    sensor: str
    radar: str
    grid_size: tuple[int, int]
    resampling: Literal["crop", "area"]
    invalid_range_rows: int

    def __post_init__(self) -> None:
        if not isinstance(self.sensor, str) or not self.sensor.strip():
            raise ValueError("sensor must be a nonempty identifier")
        if not isinstance(self.radar, str) or not self.radar.strip():
            raise ValueError("radar must name the target hardware")
        if not isinstance(self.grid_size, (list, tuple)) or len(self.grid_size) != 2:
            raise ValueError("grid_size must contain two positive integers")
        if not all(type(n) is int and n > 0 for n in self.grid_size):
            raise ValueError("grid_size must contain two positive integers")
        object.__setattr__(self, "grid_size", tuple(self.grid_size))
        if self.resampling not in ("crop", "area"):
            raise ValueError("resampling must be 'crop' or 'area'")
        if (
            type(self.invalid_range_rows) is not int
            or not 0 <= self.invalid_range_rows < self.grid_size[0]
        ):
            raise ValueError(
                "invalid_range_rows must leave at least one valid range bin"
            )

    def validate_bundle(self, bundle: BundleConfig) -> None:
        """Check the acquisition ID and grid against an exported checkpoint."""
        if bundle.sensor != self.sensor:
            raise ValueError(
                f"Profile sensor {self.sensor!r} does not match bundle sensor {bundle.sensor!r}"
            )
        size = bundle.model.get("sample_size")
        grid = (size, size) if isinstance(size, int) else size
        if not isinstance(grid, (list, tuple)) or tuple(grid) != self.grid_size:
            raise ValueError(
                f"Profile grid {self.grid_size} does not match bundle sample_size {size!r}"
            )
        if self.invalid_range_rows != bundle.model.get("invalid_range_rows"):
            raise ValueError("Profile and bundle use different invalid range rows")

    @classmethod
    def from_file(cls, path: str | Path) -> SensorProfile:
        """Read a profile matching the schema of the bundled JSON presets."""
        return cls._from_json(Path(path).read_text(encoding="utf-8"))

    @classmethod
    def _from_json(cls, content: str) -> SensorProfile:
        data = json.loads(content)
        if not isinstance(data, dict):
            raise ValueError("Expected a sensor profile JSON object")
        try:
            return cls(**data)
        except TypeError as exc:
            raise ValueError(f"Invalid sensor profile fields: {exc}") from exc


def list_sensor_profiles() -> tuple[str, ...]:
    """Return the installed sensor preset names in stable order."""
    entries = files("raforge.sensors").joinpath("presets").iterdir()
    return tuple(
        sorted(entry.name[:-5] for entry in entries if entry.name.endswith(".json"))
    )


@lru_cache(maxsize=16)
def get_sensor_profile(sensor: str) -> SensorProfile:
    """Resolve an installed profile by its sensor name."""
    names = list_sensor_profiles()
    if sensor not in names:
        raise ValueError(
            f"Unknown sensor {sensor!r}. Installed profiles: {', '.join(names)}"
        )
    resource = files("raforge.sensors").joinpath("presets", f"{sensor}.json")
    profile = SensorProfile._from_json(resource.read_text(encoding="utf-8"))
    if profile.sensor != sensor:
        raise ValueError(f"Profile {sensor!r} declares sensor {profile.sensor!r}")
    return profile
