"""Versioned manifest for a self-contained RaForge sensor bundle."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def validate_sensor(sensor: str) -> str:
    """Return a lowercase sensor identifier suitable for a Hub subdirectory."""
    if not isinstance(sensor, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", sensor):
        raise ValueError("sensor must be a lowercase identifier, e.g. 'kradar'")
    return sensor


@dataclass(frozen=True)
class BundleConfig:
    """The format version, sensor, constructor arguments and optional weight digest."""

    sensor: str
    model: dict[str, Any]
    weights_sha256: str | None = None
    format_version: int = 1

    def __post_init__(self) -> None:
        if type(self.format_version) is not int or self.format_version != 1:
            raise ValueError(
                f"Unsupported RaForge bundle format version: {self.format_version!r}"
            )
        validate_sensor(self.sensor)
        if not isinstance(self.model, dict):
            raise ValueError(
                "Bundle 'model' must be a dictionary of RaForgeModel constructor arguments"
            )
        if self.weights_sha256 is not None and not (
            isinstance(self.weights_sha256, str)
            and re.fullmatch(r"[a-f0-9]{64}", self.weights_sha256)
        ):
            raise ValueError(
                "weights_sha256 must be a 64-character lowercase hexadecimal digest"
            )

    @classmethod
    def read(cls, path: Path) -> BundleConfig:
        """Read the manifest without constructing a model or opening its weights."""
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Select a sensor subfolder or pass its directory."
            )
        data = json.loads(path.read_text(encoding="utf-8"))
        if (
            not isinstance(data, dict)
            or not {"format_version", "sensor", "model"} <= data.keys()
        ):
            raise ValueError(f"Expected a versioned RaForge sensor manifest in {path}")
        if "weights_sha256" in data and data["weights_sha256"] is None:
            raise ValueError("weights_sha256 must be a digest when present")
        return cls(
            format_version=data["format_version"],
            sensor=data["sensor"],
            model=data["model"],
            weights_sha256=data.get("weights_sha256"),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the public manifest in its on-disk JSON layout."""
        manifest = {
            "format_version": self.format_version,
            "sensor": self.sensor,
            "model": self.model,
        }
        if self.weights_sha256 is not None:
            manifest["weights_sha256"] = self.weights_sha256
        return manifest
