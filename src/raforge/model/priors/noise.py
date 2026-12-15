"""Range-, Azimuth-, and white-noise mixture using shared response shapes."""

import math

import torch
from torch import nn

from .response import GlobalSincResponse, apply_axis_response


class DirectionalNoise(nn.Module):
    def __init__(
        self,
        response: GlobalSincResponse,
        energies=(0.4, 0.4, 0.2),
        white_energy_min=0.15,
    ) -> None:
        super().__init__()
        self.response = response
        self.white_energy_min = float(white_energy_min)
        er, ea, ew = map(float, energies)
        if not 0 <= self.white_energy_min < 1:
            raise ValueError("white_energy_min must lie in [0, 1)")
        if (
            not all(math.isfinite(e) and e >= 0 for e in (er, ea, ew))
            or abs(er + ea + ew - 1.0) > 1e-6
            or ew < self.white_energy_min
        ):
            raise ValueError(
                "directional energy initializations must sum to one and respect white_energy_min"
            )
        qw = (ew - self.white_energy_min) / (1.0 - self.white_energy_min)
        remaining_q = 1.0 - qw
        qr = remaining_q * er / max(er + ea, 1e-8)
        qa = remaining_q - qr
        self.energy_logits = nn.Parameter(
            torch.tensor([math.log(max(x, 1e-8)) for x in (qr, qa, qw)])
        )

    def set_energy_trainable(self, trainable: bool) -> None:
        self.energy_logits.requires_grad_(bool(trainable))

    def energy_proportions(self):
        q = self.energy_logits.softmax(0)
        white = self.white_energy_min + (1 - self.white_energy_min) * q[2]
        remaining = 1 - white
        ra = q[:2] / q[:2].sum().clamp_min(1e-8)
        return torch.stack((remaining * ra[0], remaining * ra[1], white))

    @property
    def range_noise_kernel(self):
        k = self.response.range_control_kernel
        return k / k.square().sum().sqrt().clamp_min(1e-8)

    @property
    def azimuth_noise_kernel(self):
        k = self.response.azimuth_control_kernel
        return k / k.square().sum().sqrt().clamp_min(1e-8)

    def forward(
        self,
        shape,
        device,
        dtype,
        generator=None,
        valid_range_mask=None,
        directional=True,
    ):
        eps = [
            torch.randn(shape, device=device, dtype=dtype, generator=generator)
            for _ in range(3)
        ]
        xr = (
            apply_axis_response(
                eps[0], self.range_noise_kernel.to(device=device, dtype=dtype), "range"
            )
            if directional
            else eps[0]
        )
        xa = (
            apply_axis_response(
                eps[1],
                self.azimuth_noise_kernel.to(device=device, dtype=dtype),
                "azimuth",
            )
            if directional
            else eps[1]
        )
        xw = eps[2]
        pi = self.energy_proportions().to(device=device, dtype=dtype)
        if not directional:
            pi = pi.new_tensor((0.0, 0.0, 1.0))
        combined = pi[0].sqrt() * xr + pi[1].sqrt() * xa + pi[2].sqrt() * xw
        if valid_range_mask is not None:
            mask = (
                valid_range_mask[:, None]
                if valid_range_mask.ndim == 3
                else valid_range_mask
            )
            xr, xa, xw, combined = [
                x.masked_fill(~mask, 0) for x in (xr, xa, xw, combined)
            ]
        return {
            "directional_noise_range": xr,
            "directional_noise_azimuth": xa,
            "directional_noise_white": xw,
            "directional_noise_combined": combined,
            "energy_proportions": pi,
        }
