"""Fine-tuning with the model's native diffusion and echo-alignment losses."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import torch

from ..inference import RaForgePipeline
from .data import prepare_training_batch


@dataclass(frozen=True)
class TrainingConfig:
    """Use one epoch by default. With both limits, stop at the first one reached."""

    epochs: int | None = None
    max_steps: int | None = None
    learning_rate: float = 1e-5
    weight_decay: float = 1e-5
    max_grad_norm: float = 1.0

    def __post_init__(self) -> None:
        if self.epochs is None and self.max_steps is None:
            object.__setattr__(self, "epochs", 1)
        for name in ("epochs", "max_steps"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{name} must be a positive integer")
        for name in ("learning_rate", "max_grad_norm"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and nonnegative")


@dataclass(frozen=True)
class EpochResult:
    """Statistics for the consumed part of one epoch, with sample-weighted loss."""

    epoch: int
    steps: int
    samples: int
    mean_loss: float


def train(
    pipeline: RaForgePipeline,
    loader: Iterable[Sequence[torch.Tensor]],
    config: TrainingConfig = TrainingConfig(),
    *,
    on_epoch_end: Callable[[EpochResult], None] | None = None,
) -> list[EpochResult]:
    """Update an occupancy-conditioned pipeline in place on its current device.

    Each batch contains normalized tensors (lidar, target) of shapes
    (B,T,H,W) and (B,H,W). The checkpoint defines the grid and invalid rows.
    A step budget spanning multiple epochs requires a re-iterable loader.
    The caller controls random seeds, shuffling and bundle destination.
    """
    model = pipeline.model
    if model.config.ra_motion_mode != "no_flow":
        raise ValueError("Occupancy-only training requires a no_flow model")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    history: list[EpochResult] = []
    total_steps = 0
    was_training = model.training
    model.train()
    try:
        while config.epochs is None or len(history) < config.epochs:
            samples = steps = 0
            loss_sum = 0.0
            for lidar, target in loader:
                lidar, target, valid = prepare_training_batch(model, lidar, target)
                optimizer.zero_grad(set_to_none=True)
                loss, _ = model.compute_loss(
                    lidar, None, target, valid_range_mask=valid
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), config.max_grad_norm, error_if_nonfinite=True
                )
                optimizer.step()
                samples += len(target)
                loss_sum += loss.detach().item() * len(target)
                steps += 1
                total_steps += 1
                if total_steps == config.max_steps:
                    break
            if not steps:
                raise ValueError(
                    "Training loader yielded no batches. Use a nonempty, re-iterable loader for multiple epochs."
                )
            result = EpochResult(len(history) + 1, steps, samples, loss_sum / samples)
            history.append(result)
            if on_epoch_end is not None:
                on_epoch_end(result)
            if total_steps == config.max_steps:
                break
    finally:
        model.train(was_training)
    return history
