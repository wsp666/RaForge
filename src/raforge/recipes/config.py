"""Schema for self-contained, weight-free training recipes."""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

from ..io.config import validate_sensor

if TYPE_CHECKING:
    from ..model import RaForgeModel


@dataclass(frozen=True)
class TrainingSettings:
    """Optimization settings. Batch size is per process; warmup is in optimizer steps."""

    optimizer: str
    learning_rate: float
    weight_decay: float
    betas: tuple[float, float]
    eps: float
    scheduler: str
    warmup_steps: int
    min_lr: float
    max_epochs: int
    batch_size: int
    accumulate_grad_batches: int
    num_workers: int
    precision: str
    gradient_clip_val: float
    find_unused_parameters: bool
    seed: int
    monitor: str
    monitor_mode: str
    early_stop_patience: int

    def __post_init__(self) -> None:
        if self.optimizer != "adamw" or self.scheduler != "cosine":
            raise ValueError("Scratch training supports AdamW with a cosine schedule")
        if self.monitor != "val/loss" or self.monitor_mode != "min":
            raise ValueError("Checkpoint selection requires minimizing val/loss")
        if self.precision not in {"16-mixed", "bf16-mixed", "32-true"}:
            raise ValueError("precision must be 16-mixed, bf16-mixed, or 32-true")
        if (
            type(self.accumulate_grad_batches) is not int
            or self.accumulate_grad_batches != 1
        ):
            raise ValueError("The scratch trainer requires accumulate_grad_batches=1")
        for name in (
            "max_epochs",
            "batch_size",
            "warmup_steps",
            "num_workers",
            "early_stop_patience",
        ):
            value = getattr(self, name)
            minimum = 1 if name in {"max_epochs", "batch_size"} else 0
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")
        if type(self.find_unused_parameters) is not bool:
            raise ValueError("find_unused_parameters must be boolean")
        for name in (
            "learning_rate",
            "weight_decay",
            "eps",
            "min_lr",
            "gradient_clip_val",
        ):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite nonnegative number")
        if self.learning_rate == 0 or self.eps == 0 or self.min_lr > self.learning_rate:
            raise ValueError(
                "AdamW needs positive learning_rate/eps and min_lr <= learning_rate"
            )
        if (
            not isinstance(self.betas, (list, tuple))
            or len(self.betas) != 2
            or any(
                type(beta) not in (int, float) or not 0 <= beta < 1
                for beta in self.betas
            )
        ):
            raise ValueError("betas must contain two numbers in [0, 1)")
        object.__setattr__(self, "betas", tuple(self.betas))


@dataclass(frozen=True)
class TrainingRecipe:
    """Architecture and training settings for a sensor."""

    sensor: str
    model_config: dict[str, Any]
    training: TrainingSettings

    def __post_init__(self) -> None:
        validate_sensor(self.sensor)
        if not isinstance(self.model_config, dict) or not self.model_config:
            raise ValueError(
                "model must be a nonempty dictionary of RaForgeModel arguments"
            )

    def build_model(self) -> RaForgeModel:
        """Initialize fresh parameters using the caller's PyTorch RNG state."""
        from ..model import RaForgeModel

        return RaForgeModel(**deepcopy(self.model_config))

    def to_dict(self) -> dict[str, Any]:
        """Export an independent, JSON-compatible recipe for another run or sensor."""
        training = asdict(self.training)
        training["betas"] = list(training["betas"])
        result = {
            "format_version": 1,
            "sensor": self.sensor,
            "model": deepcopy(self.model_config),
            "training": training,
        }
        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainingRecipe:
        if (
            not isinstance(data, dict)
            or type(data.get("format_version")) is not int
            or data["format_version"] != 1
        ):
            raise ValueError("Expected RaForge training recipe format_version 1")
        unknown = data.keys() - {
            "format_version",
            "sensor",
            "model",
            "training",
            "reference_run",
        }
        if unknown:
            raise ValueError(
                f"Unknown training recipe keys: {', '.join(sorted(unknown))}"
            )
        try:
            return cls(
                sensor=data["sensor"],
                model_config=deepcopy(data["model"]),
                training=TrainingSettings(**{"max_epochs": 100, **data["training"]}),
            )
        except (KeyError, TypeError) as error:
            raise ValueError(f"Invalid training recipe: {error}") from error
