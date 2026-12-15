"""Read and write NumPy arrays at the command-line boundary."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


def load_array(path: Path, *, mmap: bool = False) -> np.ndarray:
    import numpy as np

    if path.suffix.lower() != ".npy":
        raise ValueError(f"Expected a .npy file: {path}")
    array = np.load(path, allow_pickle=False, mmap_mode="r" if mmap else None)
    if not isinstance(array, np.ndarray):
        array.close()
        raise ValueError(f"Expected a single NumPy array: {path}")
    return array


def validate_output(path: Path, *inputs: Path | None) -> None:
    if path.suffix.lower() != ".npy":
        raise ValueError("--output requires a .npy filename")
    if any(p is not None and p.resolve() == path.resolve() for p in inputs):
        raise ValueError("--output must be distinct from input files")


def write_array(array: np.ndarray, destination: Path) -> None:
    import numpy as np

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as stage:
        temp = Path(stage) / "result.npy"
        np.save(temp, array, allow_pickle=False)
        temp.replace(destination)
