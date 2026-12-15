"""Sparse LiDAR-centred peak amplitude prediction."""

import torch
import torch.nn.functional as F
from torch import nn


class SparsePeakHead(nn.Module):
    def __init__(
        self,
        feature_channels: int,
        hidden_channels: int = 64,
        predict_visibility: bool = True,
    ) -> None:
        super().__init__()
        self.predict_visibility = bool(predict_visibility)
        self.net = nn.Sequential(
            nn.Conv2d(feature_channels + 2, hidden_channels, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, 2 if predict_visibility else 1, 1),
        )

    def forward(
        self, spatial_features: torch.Tensor, reflector_mask: torch.Tensor
    ) -> torch.Tensor:
        if spatial_features.shape[-2:] != reflector_mask.shape[-2:]:
            spatial_features = F.interpolate(
                spatial_features,
                reflector_mask.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        h, w = reflector_mask.shape[-2:]
        r = (
            torch.linspace(
                0, 1, h, device=reflector_mask.device, dtype=reflector_mask.dtype
            )
            .view(1, 1, h, 1)
            .expand(reflector_mask.shape[0], 1, h, w)
        )
        a = (
            torch.linspace(
                -1, 1, w, device=reflector_mask.device, dtype=reflector_mask.dtype
            )
            .view(1, 1, 1, w)
            .expand(reflector_mask.shape[0], 1, h, w)
        )
        raw = self.net(torch.cat((spatial_features, r, a), 1))
        effective = torch.sigmoid(raw[:, :1])
        if self.predict_visibility:
            effective = effective * torch.sigmoid(raw[:, 1:2])
        return reflector_mask * effective
