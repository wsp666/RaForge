"""Control-directed cosine diffusion in full-resolution residual coordinates."""

from __future__ import annotations

import math
from typing import ClassVar

import torch
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.schedulers.scheduling_utils import SchedulerMixin


def _cosine_alpha_bar(num_steps: int) -> torch.Tensor:
    s = 0.008
    x = torch.linspace(0, num_steps, num_steps + 1, dtype=torch.float64)
    f = torch.cos(((x / num_steps + s) / (1 + s)) * math.pi / 2).square()
    f = f / f[0]
    return torch.cumprod(1 - (1 - f[1:] / f[:-1]).clamp(0, 0.999), 0).float()


class DirectionalPriorScheduler(SchedulerMixin, ConfigMixin):
    """Cosine scheduler for y_t=a_t*y0+s_t*xi and z_t=c0+y_t."""

    order = 1
    _compatibles: ClassVar[list[str]] = []

    @register_to_config
    def __init__(
        self,
        num_train_timesteps=100,
        beta_schedule="squaredcos_cap_v2",
        prediction_type="v_prediction",
    ):
        if beta_schedule != "squaredcos_cap_v2" or prediction_type != "v_prediction":
            raise ValueError("RaForge requires cosine scheduling and v_prediction")
        if num_train_timesteps < 1:
            raise ValueError("num_train_timesteps must be positive")
        self.alphas_cumprod = _cosine_alpha_bar(int(num_train_timesteps))
        self.signal_coefficients = self.alphas_cumprod.sqrt()
        self.noise_coefficients = (1 - self.alphas_cumprod).sqrt()
        self.sigmas = self.noise_coefficients
        self.init_noise_sigma = float(self.sigmas[-1])
        self.timesteps = torch.arange(num_train_timesteps - 1, -1, -1)

    @staticmethod
    def _expand(values, samples):
        return values.reshape((-1,) + (1,) * (samples.ndim - 1))

    def coefficients(self, timesteps, sample):
        return (
            self._expand(self.signal_coefficients.to(sample)[timesteps], sample),
            self._expand(self.noise_coefficients.to(sample)[timesteps], sample),
        )

    def add_noise(self, y0, noise, timesteps):
        a, s = self.coefficients(timesteps, y0)
        return a * y0 + s * noise

    def get_velocity(self, y0, noise, timesteps):
        a, s = self.coefficients(timesteps, y0)
        return a * noise - s * y0

    def recover_residual_and_noise(self, yt, velocity, timesteps):
        a, s = self.coefficients(timesteps, yt)
        return a * yt - s * velocity, s * yt + a * velocity

    def markov_coefficients(self, timestep):
        if timestep < 1:
            raise ValueError("Markov transition requires timestep >= 1")
        a, ap = (
            self.signal_coefficients[timestep],
            self.signal_coefficients[timestep - 1],
        )
        s, sp = self.noise_coefficients[timestep], self.noise_coefficients[timestep - 1]
        kappa = a / ap
        return kappa, (s.square() - kappa.square() * sp.square()).clamp_min(0).sqrt()

    def markov_step(self, z_previous, control, noise, timestep):
        kappa, lam = self.markov_coefficients(int(timestep))
        return kappa * z_previous + (1 - kappa) * control + lam * noise

    def inference_timesteps(self, num_inference_steps, device=None):
        """Build a local reverse schedule so concurrent samplers can use different NFEs."""
        if (
            not isinstance(num_inference_steps, int)
            or not 1 <= num_inference_steps <= self.config.num_train_timesteps
        ):
            raise ValueError(
                f"num_inference_steps must be an integer in [1, {self.config.num_train_timesteps}]"
            )
        return torch.unique_consecutive(
            torch.linspace(
                self.config.num_train_timesteps - 1,
                0,
                int(num_inference_steps),
                device=device,
            )
            .round()
            .long()
        )

    def set_timesteps(self, num_inference_steps, device=None):
        self.timesteps = self.inference_timesteps(num_inference_steps, device)
