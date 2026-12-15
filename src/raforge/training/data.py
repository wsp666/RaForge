"""NumPy dataset adapter for paired, sensor-aligned training windows."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ..inference import prepare_inputs
from ..model import RaForgeModel


class PairedSpectra(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Read one chronological LiDAR window and its last-frame radar target.

    Supply frame-normalized .npy arrays shaped (N,T,H,W) and (N,H,W).
    Memory mapping keeps only the requested pairs in working memory.
    """

    def __init__(
        self,
        lidar_path: str | Path,
        target_path: str | Path,
        window: int,
        grid: int | Sequence[int],
        invalid_rows: int,
    ) -> None:
        self.lidar = np.load(lidar_path, mmap_mode="r", allow_pickle=False)
        self.targets = np.load(target_path, mmap_mode="r", allow_pickle=False)
        if not isinstance(self.lidar, np.ndarray) or not isinstance(
            self.targets, np.ndarray
        ):
            raise ValueError("Expected two individual .npy training arrays")
        height, width = (grid, grid) if isinstance(grid, int) else grid
        if (
            self.lidar.ndim != 4
            or self.lidar.shape[1:] != (window, height, width)
            or self.targets.shape != (len(self.lidar), height, width)
        ):
            raise ValueError(
                f"Expected paired arrays of shape (N,{window},{height},{width}) and (N,{height},{width})"
            )
        if not len(self.lidar):
            raise ValueError("The training set is empty")
        if not 0 <= invalid_rows < height:
            raise ValueError("invalid_rows must leave at least one valid range row")
        self.invalid_rows = invalid_rows

    def __len__(self) -> int:
        return len(self.lidar)

    def _frame_tensor(self, frame: np.ndarray, index: int) -> torch.Tensor:
        # Copy the read-only mapping before masking or sharing it with torch.
        if np.iscomplexobj(frame):
            raise ValueError(f"Sample {index} must contain real-valued intensities")
        value = torch.from_numpy(np.array(frame, dtype=np.float32, copy=True))
        value[..., : self.invalid_rows, :] = 0
        if not ((value >= 0) & (value <= 1)).all():
            raise ValueError(
                f"Sample {index} must contain finite frame-normalized values in [0, 1]"
            )
        return value

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self._frame_tensor(self.lidar[index], index), self._frame_tensor(
            self.targets[index], index
        )


def prepare_training_batch(
    model: RaForgeModel, lidar: torch.Tensor, target: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply the same valid-cell and normalization contract used by inference."""
    grid = model.config.sample_size
    height = grid if isinstance(grid, int) else grid[0]
    if not 0 <= model.config.invalid_range_rows < height:
        raise ValueError("Training requires at least one valid range row")
    parameter = next(model.parameters())
    inputs = prepare_inputs(
        lidar,
        window_size=model.config.window_size,
        sample_size=grid,
        invalid_range_rows=model.config.invalid_range_rows,
        device=parameter.device,
        dtype=parameter.dtype,
    )
    valid = inputs.valid_range_mask
    if target.shape != valid[:, -1].shape or target.is_complex():
        raise ValueError(
            "Expected real-valued radar targets with shape (B,H,W) on the model grid"
        )
    return inputs.lidar, target.to(parameter).masked_fill(~valid[:, -1], 0), valid
