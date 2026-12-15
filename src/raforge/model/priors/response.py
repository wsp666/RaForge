"""Dataset-level Range and Azimuth sinc-like intensity responses."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


def apply_axis_response(
    value: torch.Tensor, kernel: torch.Tensor, axis: str
) -> torch.Tensor:
    """Filter a single-channel RA field along one axis with reflected boundaries."""
    if axis not in {"range", "azimuth"}:
        raise ValueError(f"Expected range or azimuth axis, got {axis!r}")
    length = kernel.numel()
    radius = length // 2
    bins = value.shape[-2 if axis == "range" else -1]
    if radius >= bins:
        raise ValueError(
            f"{axis} response radius {radius} requires more than {radius} bins, got {bins}"
        )
    if axis == "range":
        return F.conv2d(
            F.pad(value, (0, 0, radius, radius), mode="reflect"),
            kernel.view(1, 1, length, 1),
        )
    return F.conv2d(
        F.pad(value, (radius, radius, 0, 0), mode="reflect"),
        kernel.view(1, 1, 1, length),
    )


def _inverse_sigmoid(value: float) -> float:
    value = min(max(value, 1e-6), 1.0 - 1e-6)
    return math.log(value / (1.0 - value))


class BoundedScalar(nn.Module):
    """A scalar constrained to a closed interval by a sigmoid."""

    def __init__(self, initial: float, lower: float, upper: float) -> None:
        super().__init__()
        if not lower < upper or not lower <= initial <= upper:
            raise ValueError(f"invalid bounded scalar: {lower} <= {initial} <= {upper}")
        fraction = (initial - lower) / (upper - lower)
        self.raw = nn.Parameter(torch.tensor(_inverse_sigmoid(fraction)))
        self.lower, self.upper = float(lower), float(upper)

    def forward(self) -> torch.Tensor:
        return self.lower + torch.sigmoid(self.raw) * (self.upper - self.lower)


class GlobalSincResponse(nn.Module):
    """Exactly one global nonnegative response for each image axis."""

    def __init__(
        self,
        range_kernel_size: int,
        azimuth_kernel_size: int,
        range_width: float,
        azimuth_width: float,
        range_decay: float,
        azimuth_decay: float,
        exponent: float = 2.0,
        bounds: dict | None = None,
    ) -> None:
        super().__init__()
        if any(
            type(size) is not int or size < 1 or size % 2 == 0
            for size in (range_kernel_size, azimuth_kernel_size)
        ):
            raise ValueError("response kernel sizes must be positive odd integers")
        bounds = bounds or {}

        def limits(name, value, floor):
            configured = bounds.get(name)
            return (
                tuple(configured)
                if configured
                else (max(floor, 0.5 * value), max(floor + 1e-4, 2 * value))
            )

        rw = limits("range_width", range_width, 0.5)
        aw = limits("azimuth_width", azimuth_width, 0.5)
        rd = limits("range_decay", range_decay, 0.0)
        ad = limits("azimuth_decay", azimuth_decay, 0.0)
        ex = tuple(bounds.get("exponent", (1.0, 4.0)))
        self.range_width = BoundedScalar(range_width, *rw)
        self.azimuth_width = BoundedScalar(azimuth_width, *aw)
        self.range_decay = BoundedScalar(range_decay, *rd)
        self.azimuth_decay = BoundedScalar(azimuth_decay, *ad)
        self.exponent = BoundedScalar(exponent, *ex)
        self.range_kernel_size = int(range_kernel_size)
        self.azimuth_kernel_size = int(azimuth_kernel_size)

    @staticmethod
    def _kernel(
        size: int, width: torch.Tensor, decay: torch.Tensor, exponent: torch.Tensor
    ) -> torch.Tensor:
        u = torch.arange(size, device=width.device, dtype=width.dtype) - size // 2
        response = torch.sinc(u / width).abs().pow(exponent) * torch.exp(
            -decay * u.abs()
        )
        return response / response[size // 2].clamp_min(1e-8)

    @property
    def range_control_kernel(self) -> torch.Tensor:
        return self._kernel(
            self.range_kernel_size,
            self.range_width(),
            self.range_decay(),
            self.exponent(),
        )

    @property
    def azimuth_control_kernel(self) -> torch.Tensor:
        return self._kernel(
            self.azimuth_kernel_size,
            self.azimuth_width(),
            self.azimuth_decay(),
            self.exponent(),
        )
