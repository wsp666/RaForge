"""Map sensor-aligned scalar RA slices onto the released checkpoint grids."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .profiles import SensorProfile, get_sensor_profile

if TYPE_CHECKING:
    import numpy as np
    import torch


def prepare_ra_grid(
    frames: torch.Tensor | np.ndarray,
    *,
    sensor: str | SensorProfile,
) -> torch.Tensor:
    """Prepare LiDAR occupancy or radar intensity. Leading dimensions are preserved.

    Input axes end in (range, azimuth) in the acquisition's native bin order.
    Each output slice is independently normalized over valid range rows.
    """
    import numpy as np
    import torch
    import torch.nn.functional as F

    profile = get_sensor_profile(sensor) if isinstance(sensor, str) else sensor
    height, width = profile.grid_size
    if isinstance(frames, np.ndarray) and (
        not frames.flags.writeable or any(stride < 0 for stride in frames.strides)
    ):
        frames = frames.copy()
    x = torch.as_tensor(frames)
    if (
        x.ndim < 2
        or x.shape[-2] < height
        or x.shape[-1] < width
        or x.numel() == 0
        or x.is_complex()
    ):
        raise ValueError(
            f"Expected real, nonempty scalar RA slices at least {height} × {width}"
        )
    x = x.to(torch.float32)
    if not torch.isfinite(x).all():
        raise ValueError("RA slices must contain finite values")
    if profile.resampling == "crop":
        x = x[..., :height, :width]
    elif x.shape[-2:] != profile.grid_size:
        leading = x.shape[:-2]
        x = F.interpolate(
            x.reshape(-1, 1, *x.shape[-2:]), profile.grid_size, mode="area"
        )
        x = x.reshape(*leading, height, width)

    valid = x[..., profile.invalid_range_rows :, :]
    minimum = valid.amin(dim=(-2, -1), keepdim=True)
    span = valid.amax(dim=(-2, -1), keepdim=True) - minimum
    normalized = (valid - minimum) / span.clamp_min(1e-6)
    normalized = torch.where(span > 1e-6, normalized.clamp(0, 1), 0.0)
    return F.pad(normalized, (0, 0, profile.invalid_range_rows, 0))
