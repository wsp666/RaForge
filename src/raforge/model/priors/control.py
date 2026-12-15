"""Center-preserving deterministic Range/Azimuth control formation."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from .response import GlobalSincResponse, apply_axis_response


class SincControlBuilder(nn.Module):
    """Form a bounded prior from reflector peaks, axial sidelobes and their coupling."""

    def __init__(
        self,
        response: GlobalSincResponse,
        gamma_range_max=1.0,
        gamma_azimuth_max=1.0,
        gamma_coupled_max=0.5,
        gamma_init=0.1,
        background_init=0.01,
        response_gain_init=1.0,
    ) -> None:
        super().__init__()
        self.response = response
        self.gamma_max = (gamma_range_max, gamma_azimuth_max, gamma_coupled_max)
        self.raw_gamma = nn.Parameter(
            torch.full((3,), math.log(gamma_init / (1 - gamma_init)))
        )
        self.background_logit = nn.Parameter(
            torch.tensor(math.log(background_init / (1 - background_init)))
        )
        self.raw_response_gain = nn.Parameter(
            torch.tensor(math.log(math.expm1(response_gain_init)))
        )

    def forward(self, sparse_peak_map, enable_sidelobes=True):
        range_kernel, azimuth_kernel = (
            self.response.range_control_kernel.clone(),
            self.response.azimuth_control_kernel.clone(),
        )
        range_kernel[range_kernel.numel() // 2] = 0
        azimuth_kernel[azimuth_kernel.numel() // 2] = 0
        range_sidelobes = apply_axis_response(sparse_peak_map, range_kernel, "range")
        azimuth_sidelobes = apply_axis_response(
            sparse_peak_map, azimuth_kernel, "azimuth"
        )
        coupled_sidelobes = apply_axis_response(
            range_sidelobes, azimuth_kernel, "azimuth"
        )
        gains = torch.sigmoid(self.raw_gamma) * self.raw_gamma.new_tensor(
            self.gamma_max
        )
        formed = sparse_peak_map
        if enable_sidelobes:
            formed = (
                formed
                + gains[0] * range_sidelobes
                + gains[1] * azimuth_sidelobes
                + gains[2] * coupled_sidelobes
            )
        background, gain = (
            torch.sigmoid(self.background_logit),
            F.softplus(self.raw_response_gain),
        )
        control = background + (1 - background) * (1 - torch.exp(-gain * formed))
        return {
            "range_sidelobes": range_sidelobes,
            "azimuth_sidelobes": azimuth_sidelobes,
            "coupled_sidelobes": coupled_sidelobes,
            "sinc_control": control,
        }
