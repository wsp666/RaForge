"""Validate model-ready LiDAR windows and align optional masks and motion fields."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

Array = torch.Tensor | np.ndarray


@dataclass(frozen=True)
class InferenceInputs:
    """A batch in canonical B,T,H,W order with a full-resolution validity mask."""

    lidar: torch.Tensor
    valid_range_mask: torch.Tensor
    lidar_flow: torch.Tensor | None


def _tensor(value: Array, name: str) -> torch.Tensor:
    if isinstance(value, np.ndarray):
        # PyTorch wraps native-endian, writable buffers with positive strides.
        if not value.dtype.isnative:
            value = value.astype(value.dtype.newbyteorder("="))
        if not value.flags.writeable or any(stride < 0 for stride in value.strides):
            value = value.copy()
    elif not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a PyTorch tensor or NumPy array")
    tensor = torch.as_tensor(value)
    if tensor.is_complex():
        raise ValueError(f"{name} must contain real values")
    return tensor


def _valid_mask(
    lidar: torch.Tensor,
    supplied: Array | None,
    invalid_range_rows: int,
    single_window: bool,
) -> torch.Tensor:
    batch, frames, height, width = lidar.shape
    if not 0 <= invalid_range_rows <= height:
        raise ValueError("invalid_range_rows must fall within the range grid")
    valid = torch.ones((height, width), dtype=torch.bool, device=lidar.device)
    valid[:invalid_range_rows] = False
    if supplied is not None:
        mask = _tensor(supplied, "valid_range_mask").to(lidar.device)
        if mask.dtype != torch.bool:
            raise ValueError("valid_range_mask must have boolean dtype")
        if single_window and mask.shape == (frames, height, width):
            mask = mask.unsqueeze(0)
        if mask.shape == (batch, height, width):
            mask = mask.unsqueeze(1)
        if mask.shape not in {
            (height, width),
            (batch, 1, height, width),
            tuple(lidar.shape),
        }:
            raise ValueError(
                "Mask shape must match the spatial grid, batch or temporal window"
            )
        valid = valid & mask
    return valid.expand_as(lidar)


def prepare_inputs(
    lidar: Array,
    *,
    window_size: int,
    sample_size: int | Sequence[int],
    invalid_range_rows: int = 0,
    valid_range_mask: Array | None = None,
    lidar_flow: Array | None = None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> InferenceInputs:
    """Prepare a single normalized LiDAR window or a batch on the target device.

    Input layout is (T,H,W) or (B,T,H,W), with rows for range and columns for
    azimuth. Additional boolean masks can be (H,W), (B,H,W), or (B,T,H,W).
    A single window also accepts (T,H,W). Cells outside the combined sensor
    and input masks are set to zero. Flow uses layout (B,T-1,2,H,W).
    """
    lidar = _tensor(lidar, "lidar")
    single_window = lidar.ndim == 3
    if single_window:
        lidar = lidar.unsqueeze(0)
    height, width = (
        (sample_size, sample_size) if isinstance(sample_size, int) else sample_size
    )
    expected = (window_size, height, width)
    if lidar.ndim != 4 or lidar.numel() == 0 or tuple(lidar.shape[1:]) != expected:
        raise ValueError(
            f"Expected a nonempty LiDAR batch (B,{window_size},{height},{width}), got {tuple(lidar.shape)}"
        )
    if not dtype.is_floating_point:
        raise ValueError("The model input dtype must be floating point")
    if not lidar.is_floating_point():
        lidar = lidar.float()
    if not torch.isfinite(lidar).all() or lidar.min() < 0 or lidar.max() > 1:
        raise ValueError("LiDAR must contain finite frame-normalized values in [0,1]")
    lidar = lidar.to(device=device, dtype=dtype)
    valid = _valid_mask(lidar, valid_range_mask, invalid_range_rows, single_window)
    flow = None
    if lidar_flow is not None:
        flow = _tensor(lidar_flow, "lidar_flow")
        if single_window and flow.ndim == 4:
            flow = flow.unsqueeze(0)
        if flow.shape != (lidar.shape[0], window_size - 1, 2, height, width):
            raise ValueError("lidar_flow must have shape (B,T-1,2,H,W)")
        flow = flow.to(lidar)
        if not torch.isfinite(flow).all():
            raise ValueError("lidar_flow must contain finite values at model precision")
    return InferenceInputs(
        lidar=lidar.masked_fill(~valid, 0), valid_range_mask=valid, lidar_flow=flow
    )
