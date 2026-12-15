"""Lightweight multi-scale spatial control for the pixel-space denoiser."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn


class ControlResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        groups = min(8, out_channels)
        while out_channels % groups:
            groups -= 1
        self.skip = (
            nn.Conv2d(in_channels, out_channels, 1, stride=stride)
            if stride != 1 or in_channels != out_channels
            else nn.Identity()
        )
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.net(value) + self.skip(value)


class SpatialControlPyramid(nn.Module):
    """Convert aligned LiDAR/control maps into a small four-level pyramid."""

    def __init__(
        self,
        dense_channels: int,
        projected_input_channels: int = 32,
        pyramid_channels: Sequence[int] = (32, 64, 128, 192),
    ) -> None:
        super().__init__()
        channels = tuple(map(int, pyramid_channels))
        if not channels:
            raise ValueError("pyramid_channels cannot be empty")
        self.dense_projection = nn.Conv2d(dense_channels, projected_input_channels, 1)
        self.blocks = nn.ModuleList()
        in_channels = projected_input_channels + 5
        for index, out_channels in enumerate(channels):
            self.blocks.append(
                ControlResidualBlock(
                    in_channels, out_channels, stride=1 if index == 0 else 2
                )
            )
            in_channels = out_channels
        self.pyramid_channels = channels

    @staticmethod
    def _resize(
        value: torch.Tensor, size: tuple[int, int], binary: bool = False
    ) -> torch.Tensor:
        if value.shape[-2:] == size:
            return value
        if binary:
            return F.interpolate(value.float(), size=size, mode="nearest").to(
                value.dtype
            )
        return F.interpolate(value, size=size, mode="bilinear", align_corners=False)

    def forward(
        self,
        dense_spatial_feature: torch.Tensor,
        c0: torch.Tensor,
        lidar_reflector_mask: torch.Tensor,
        sparse_peak_map: torch.Tensor,
        range_sidelobes: torch.Tensor,
        azimuth_sidelobes: torch.Tensor,
        valid_range_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        if dense_spatial_feature.ndim != 4:
            raise ValueError(
                f"dense_spatial_feature must be BCHW, got {tuple(dense_spatial_feature.shape)}"
            )
        size = c0.shape[-2:]
        dense = self._resize(self.dense_projection(dense_spatial_feature), size)
        mask = self._resize(lidar_reflector_mask, size, binary=True)
        maps = [
            self._resize(x, size)
            for x in (c0, sparse_peak_map, range_sidelobes, azimuth_sidelobes)
        ]
        if mask.shape[1] != 1 or not torch.all((mask == 0) | (mask == 1)):
            raise ValueError(
                "lidar_reflector_mask must remain a binary single-channel map"
            )
        value = torch.cat((dense, maps[0], mask, maps[1], maps[2], maps[3]), dim=1)
        if valid_range_mask is not None:
            valid = (
                valid_range_mask[:, None]
                if valid_range_mask.ndim == 3
                else valid_range_mask
            )
            valid = self._resize(valid.float(), size, binary=True).bool()
            value = value.masked_fill(~valid, 0)
        outputs = []
        for block in self.blocks:
            value = block(value)
            outputs.append(value)
        return tuple(outputs)
