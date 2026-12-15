"""Train RaForge on paired occupancy windows and measured radar intensities."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .data import PairedSpectra as PairedSpectra
    from .engine import EpochResult as EpochResult
    from .engine import TrainingConfig as TrainingConfig
    from .engine import train as train
    from .scratch import ScratchEpochResult as ScratchEpochResult
    from .scratch import train_from_scratch as train_from_scratch

__all__ = [
    "EpochResult",
    "PairedSpectra",
    "TrainingConfig",
    "train",
    "ScratchEpochResult",
    "train_from_scratch",
]


def __getattr__(name: str):
    # Keep CLI help available without importing training dependencies.
    if name == "PairedSpectra":
        from .data import PairedSpectra

        return PairedSpectra
    if name in {"TrainingConfig", "EpochResult", "train"}:
        from . import engine

        return getattr(engine, name)
    if name in {"ScratchEpochResult", "train_from_scratch"}:
        from . import scratch

        return getattr(scratch, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
