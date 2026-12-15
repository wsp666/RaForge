from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from diffusers import UNet2DConditionModel
from torch import nn


class DirectionalUNet(nn.Module):
    """Denoise radar residuals using LiDAR tokens and spatial control at each scale."""

    def __init__(
        self,
        sample_size: Sequence[int],
        in_channels=3,
        out_channels=1,
        block_out_channels=(128, 256, 384, 512),
        layers_per_block=2,
        cross_attention_dim=256,
        attention_head_dim=8,
        norm_num_groups=8,
        control_channels=(32, 64, 128, 192),
        injection_gain_init=0.1,
        inject_down_blocks=True,
        inject_mid_block=True,
    ):
        super().__init__()
        channels = tuple(block_out_channels)
        self.unet = UNet2DConditionModel(
            sample_size=tuple(sample_size),
            in_channels=in_channels,
            out_channels=out_channels,
            block_out_channels=channels,
            layers_per_block=layers_per_block,
            down_block_types=tuple("CrossAttnDownBlock2D" for _ in channels),
            up_block_types=tuple("CrossAttnUpBlock2D" for _ in channels),
            cross_attention_dim=cross_attention_dim,
            attention_head_dim=attention_head_dim,
            norm_num_groups=norm_num_groups,
        )
        self.inject_down_blocks = bool(inject_down_blocks)
        self.inject_mid_block = bool(inject_mid_block)
        if len(control_channels) != len(channels):
            raise ValueError(
                "Each U-Net block must have a corresponding spatial control scale"
            )
        self.control_specs = [(0, channels[0])]
        for index, channel in enumerate(channels):
            self.control_specs.extend((index, channel) for _ in range(layers_per_block))
            if index < len(channels) - 1:
                self.control_specs.append((index + 1, channel))
        self.control_projections = nn.ModuleList(
            nn.Conv2d(int(control_channels[scale]), channel, 1)
            for scale, channel in self.control_specs
        )
        self.mid_control_projection = nn.Conv2d(
            int(control_channels[-1]), channels[-1], 1
        )
        raw_gain = math.log(injection_gain_init / (1.0 - injection_gain_init))
        self.raw_injection_gains = nn.Parameter(
            torch.full((len(control_channels),), raw_gain)
        )

    @property
    def injection_gains(self) -> torch.Tensor:
        return torch.sigmoid(self.raw_injection_gains)

    def _additional_residuals(self, features):
        if len(features) != len(self.raw_injection_gains):
            raise ValueError(
                f"expected {len(self.raw_injection_gains)} spatial control scales, got {len(features)}"
            )
        gains = self.injection_gains
        down = []
        for projection, (scale, _) in zip(self.control_projections, self.control_specs):
            feature = features[scale]
            down.append(gains[scale].to(feature) * projection(feature))
        mid = gains[-1].to(features[-1]) * self.mid_control_projection(features[-1])
        return tuple(down), mid

    def forward(
        self,
        z_t,
        c0,
        lidar_reflector_mask,
        timesteps,
        encoder_hidden_states,
        spatial_control_features=None,
    ):
        sample = torch.cat([z_t, c0, lidar_reflector_mask], dim=1)
        down = mid = None
        if spatial_control_features is not None and (
            self.inject_down_blocks or self.inject_mid_block
        ):
            down, mid = self._additional_residuals(spatial_control_features)
            # Diffusers selects its ControlNet residual path when both arguments are set.
            if not self.inject_down_blocks:
                down = tuple(torch.zeros_like(item) for item in down)
            if not self.inject_mid_block:
                mid = torch.zeros_like(mid)
        return self.unet(
            sample,
            timesteps,
            encoder_hidden_states=encoder_hidden_states,
            down_block_additional_residuals=down,
            mid_block_additional_residual=mid,
        ).sample
