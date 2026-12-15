"""Streaming reductions for one radar scene."""

from dataclasses import dataclass

import torch

from .metrics import lidar_local_similarity, response_profile_errors


@dataclass(frozen=True)
class SceneScores:
    """D_RP is undefined when the scene contains no eligible measured peaks."""

    frames: int
    peaks: int
    d_rp: float | None
    s_l: float


class SceneEvaluator:
    """Accumulate profile error per peak and local similarity per frame."""

    def __init__(self, *, invalid_rows: int = 6) -> None:
        if type(invalid_rows) is not int or invalid_rows < 0:
            raise ValueError("invalid_rows must be a nonnegative integer")
        self._invalid_rows = invalid_rows
        self._frames = 0
        self._peaks = 0
        self._profile_error = 0.0
        self._similarity = 0.0

    @torch.no_grad()
    def update(
        self, prediction: torch.Tensor, target: torch.Tensor, lidar: torch.Tensor
    ) -> None:
        """Add a batch of aligned (B,H,W) maps; lidar may also be a (B,T,H,W) window."""
        if lidar.ndim == 4:
            if lidar.shape[1] < 1:
                raise ValueError("LiDAR windows must include the reference frame")
            lidar = lidar[:, -1]
        if any(value.is_complex() for value in (prediction, target, lidar)):
            raise ValueError("Evaluation requires real-valued radar and LiDAR maps")
        prediction, target, lidar = prediction.float(), target.float(), lidar.float()
        for name, value in (
            ("prediction", prediction),
            ("target", target),
            ("lidar", lidar),
        ):
            if value.ndim != 3 or value.numel() == 0:
                raise ValueError(
                    f"{name} must contain a nonempty batch of scalar RA maps"
                )
            if not torch.isfinite(value).all():
                raise ValueError(f"{name} must contain finite real values")
            if value.min() < 0 or value.max() > 1:
                raise ValueError(
                    f"{name} must contain frame-normalized values in [0, 1]"
                )

        similarities = lidar_local_similarity(
            prediction, target, lidar, invalid_rows=self._invalid_rows
        )
        errors, counts = response_profile_errors(
            prediction, target, invalid_rows=self._invalid_rows
        )
        self._profile_error += errors.double().sum().item()
        self._peaks += int(counts.sum(dtype=torch.int64).item())
        self._similarity += similarities.double().sum().item()
        self._frames += prediction.shape[0]

    def compute(self) -> SceneScores:
        if not self._frames:
            raise ValueError(
                "Update the evaluator with at least one frame before computing scores"
            )
        return SceneScores(
            frames=self._frames,
            peaks=self._peaks,
            d_rp=self._profile_error / self._peaks if self._peaks else None,
            s_l=self._similarity / self._frames,
        )
