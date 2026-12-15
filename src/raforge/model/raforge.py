"""Pixel-space sinc-controlled Range-Azimuth directional diffusion."""

from __future__ import annotations

from typing import ClassVar

import torch
import torch.nn.functional as F
from diffusers import ModelMixin
from diffusers.configuration_utils import ConfigMixin, register_to_config

from .diffusion import DirectionalPriorScheduler, DirectionalUNet, SpatialControlPyramid
from .encoders import TemporalWindowEncoder
from .priors import (
    DirectionalNoise,
    GlobalSincResponse,
    SincControlBuilder,
    SparsePeakHead,
)


class RaForgeModel(ModelMixin, ConfigMixin):
    """LiDAR-conditioned radar generator with a learned directional response prior."""

    RA_MOTION_MODES: ClassVar[set[str]] = {"no_flow", "legacy_feature_flow"}
    RESPONSE_PRIOR_MODES: ClassVar[set[str]] = {"sinc_structured", "sparse_only"}
    DIFFUSION_CENTER_MODES: ClassVar[set[str]] = {"prior_centered", "zero_centered"}
    LEGACY_ABLATION_MODES: ClassVar[dict[str, tuple[str, str, bool]]] = {
        "full_model": ("sinc_structured", "prior_centered", True),
        "sinc_control_white_noise": ("sinc_structured", "prior_centered", False),
        "sparse_control_directional_noise": ("sparse_only", "prior_centered", True),
    }

    @register_to_config
    def __init__(
        self,
        sample_size=(128, 128),
        window_size=2,
        base_channels=64,
        output_mode="intensity_only",
        condition_dim=256,
        spatial_embed_dims=(128, 256, 384),
        spatial_depths=(1, 1, 1),
        spatial_num_heads=(4, 8, 12),
        motion_source="external_flow",
        ra_motion_mode="no_flow",
        reflector_hidden_channels=64,
        predict_visibility=True,
        range_kernel_size=31,
        azimuth_kernel_size=41,
        range_width=3.0,
        azimuth_width=4.0,
        range_decay=0.08,
        azimuth_decay=0.08,
        exponent=2.0,
        parameter_bounds=None,
        gamma_range_max=1.0,
        gamma_azimuth_max=1.0,
        gamma_coupled_max=0.5,
        directional_energies=(0.4, 0.4, 0.2),
        white_energy_min=0.15,
        block_out_channels=(64, 128, 192, 256),
        layers_per_block=2,
        attention_head_dim=8,
        norm_num_groups=8,
        num_train_timesteps=100,
        beta_schedule="squaredcos_cap_v2",
        prediction_type="v_prediction",
        num_inference_steps=16,
        eta=0.0,
        deterministic=True,
        seed=0,
        min_snr_gamma=5.0,
        radar_min=None,
        radar_max=None,
        invalid_range_rows=6,
        peak_loss_enabled=False,
        peak_loss_weight=0.01,
        ablation_mode="full_model",
        response_prior_mode=None,
        diffusion_center_mode=None,
        directional_noise_enabled=None,
        spatial_control_enabled=True,
        spatial_projected_input_channels=32,
        spatial_pyramid_channels=(32, 64, 128, 192),
        spatial_injection_gain_init=0.1,
        inject_down_blocks=True,
        inject_mid_block=True,
        structure_gt_weight=4.0,
        structure_control_weight=2.0,
        structure_pooling_kernel=5,
        structure_min_weight=0.5,
        structure_max_weight=5.0,
        lidar_alignment_enabled=True,
        lidar_alignment_weight=0.05,
        lidar_alignment_window=5,
        control_alignment_enabled=True,
        control_alignment_weight=0.02,
        control_alignment_window=5,
        detach_control_in_diffusion_forward=True,
        detach_directional_noise_in_diffusion_forward=True,
        train_directional_noise_energy=False,
    ):
        super().__init__()
        if output_mode != "intensity_only":
            raise ValueError("RaForge is intensity-only")
        if ra_motion_mode not in self.RA_MOTION_MODES:
            raise ValueError(
                f"ra_motion_mode must be one of {sorted(self.RA_MOTION_MODES)}, got {ra_motion_mode!r}"
            )
        if eta != 0:
            raise ValueError("only deterministic generalized DDIM (eta=0) is supported")
        if ablation_mode not in self.LEGACY_ABLATION_MODES:
            raise ValueError(
                f"unknown legacy ablation_mode {ablation_mode!r}; expected one of "
                f"{sorted(self.LEGACY_ABLATION_MODES)}"
            )
        legacy_response, legacy_center, legacy_directional = self.LEGACY_ABLATION_MODES[
            ablation_mode
        ]
        response_prior_mode = (
            legacy_response if response_prior_mode is None else str(response_prior_mode)
        )
        diffusion_center_mode = (
            legacy_center
            if diffusion_center_mode is None
            else str(diffusion_center_mode)
        )
        directional_noise_enabled = (
            legacy_directional
            if directional_noise_enabled is None
            else bool(directional_noise_enabled)
        )
        if response_prior_mode not in self.RESPONSE_PRIOR_MODES:
            raise ValueError(
                f"response_prior_mode must be one of {sorted(self.RESPONSE_PRIOR_MODES)}, "
                f"got {response_prior_mode!r}"
            )
        if diffusion_center_mode not in self.DIFFUSION_CENTER_MODES:
            raise ValueError(
                f"diffusion_center_mode must be one of {sorted(self.DIFFUSION_CENTER_MODES)}, "
                f"got {diffusion_center_mode!r}"
            )
        self.condition_encoder = TemporalWindowEncoder(
            base_channels=base_channels,
            spatial_embed_dims=tuple(spatial_embed_dims),
            spatial_depths=tuple(spatial_depths),
            spatial_num_heads=tuple(spatial_num_heads),
            motion_source=motion_source,
            target_frame="last",
            ra_motion_mode=ra_motion_mode,
        )
        self.condition_projection = torch.nn.Linear(
            int(spatial_embed_dims[1]), condition_dim
        )
        self.peak_head = SparsePeakHead(
            base_channels, reflector_hidden_channels, predict_visibility
        )
        self.global_response = GlobalSincResponse(
            range_kernel_size,
            azimuth_kernel_size,
            range_width,
            azimuth_width,
            range_decay,
            azimuth_decay,
            exponent,
            parameter_bounds,
        )
        self.control_builder = SincControlBuilder(
            self.global_response, gamma_range_max, gamma_azimuth_max, gamma_coupled_max
        )
        if response_prior_mode == "sparse_only":
            # Response maps remain conditions and shape directional noise, but their
            # control-formation gains are mathematically inactive in this ablation.
            self.control_builder.raw_gamma.requires_grad_(False)
        self.directional_noise = DirectionalNoise(
            self.global_response, directional_energies, white_energy_min
        )
        self.directional_noise.set_energy_trainable(train_directional_noise_energy)
        self.spatial_control = SpatialControlPyramid(
            base_channels, spatial_projected_input_channels, spatial_pyramid_channels
        )
        self.denoiser = DirectionalUNet(
            sample_size,
            3,
            1,
            tuple(block_out_channels),
            layers_per_block,
            condition_dim,
            attention_head_dim,
            norm_num_groups,
            spatial_pyramid_channels,
            spatial_injection_gain_init,
            inject_down_blocks,
            inject_mid_block,
        )
        self.scheduler = DirectionalPriorScheduler(
            num_train_timesteps, beta_schedule, prediction_type
        )
        self.sample_size = tuple(sample_size)
        self.response_prior_mode = response_prior_mode
        self.diffusion_center_mode = diffusion_center_mode
        self.directional_noise_enabled = directional_noise_enabled

    @staticmethod
    def _target_mask(mask, target, reference_index=None):
        if mask is None:
            return torch.ones_like(target, dtype=torch.bool)
        mask = mask.to(device=target.device)
        if mask.ndim == 5 and mask.shape[2] == 1:
            mask = mask.squeeze(2)
        if mask.ndim == 4:
            if reference_index is None:
                mask = mask[:, -1]
            else:
                mask = mask[
                    torch.arange(mask.shape[0], device=mask.device),
                    reference_index.to(mask.device),
                ]
        if mask.ndim == 2:
            mask = mask[None]
        if mask.shape[-2:] != target.shape[-2:]:
            mask = F.interpolate(
                mask[:, None].float(), target.shape[-2:], mode="nearest"
            )[:, 0]
        return mask.bool().expand_as(target)

    def _condition_and_control(
        self,
        lidar,
        flow,
        valid_range_mask=None,
        timestamps=None,
        target_frame_index=None,
    ):
        feat, fused = self.condition_encoder(
            lidar,
            flow,
            valid_range_mask=valid_range_mask,
            timestamps=timestamps,
            target_frame_index=target_frame_index,
        )
        tokens = self.condition_projection(fused.temporal_tokens)
        idx = fused.target_frame_index
        batch = torch.arange(lidar.shape[0], device=lidar.device)
        reference = lidar[batch, idx][:, None]
        mask = (reference > 0).to(reference.dtype)
        sparse = self.peak_head(feat, mask)
        sidelobes = self.response_prior_mode == "sinc_structured"
        controls = self.control_builder(sparse, enable_sidelobes=sidelobes)
        if feat.shape[0] != lidar.shape[0] or feat.shape[-2:] != reference.shape[-2:]:
            raise RuntimeError(
                f"dense LiDAR feature shape {tuple(feat.shape)} is not aligned with reference {tuple(reference.shape)}"
            )
        return tokens, mask, sparse, controls, feat

    def _forward_diffusion_state(self, z0, c0, noise, timesteps, valid):
        if self.diffusion_center_mode == "prior_centered":
            state0 = (z0 - c0).masked_fill(~valid[:, None], 0)
        else:
            state0 = z0.masked_fill(~valid[:, None], 0)
        state_t = self.scheduler.add_noise(state0, noise, timesteps)
        noisy_input = (
            c0 + state_t if self.diffusion_center_mode == "prior_centered" else state_t
        )
        velocity_target = self.scheduler.get_velocity(state0, noise, timesteps).detach()
        return state0, state_t, noisy_input, velocity_target

    def _affine_prediction(self, predicted_state0, c0):
        if self.diffusion_center_mode == "prior_centered":
            return c0 + predicted_state0
        return predicted_state0

    def _spatial_control_features(self, feat, c0, mask, sparse, controls, valid):
        if not self.config.spatial_control_enabled:
            return None
        return self.spatial_control(
            feat,
            c0,
            mask,
            sparse,
            controls["range_sidelobes"],
            controls["azimuth_sidelobes"],
            valid,
        )

    def structure_weights(self, x0, sinc_control, valid):
        kernel = int(self.config.structure_pooling_kernel)
        padding = kernel // 2
        gt_energy = F.avg_pool2d(x0[:, None], kernel, 1, padding)
        control_energy = F.avg_pool2d(sinc_control.detach(), kernel, 1, padding)
        weight = (
            1
            + self.config.structure_gt_weight * gt_energy.clamp_min(0).sqrt()
            + self.config.structure_control_weight * control_energy.clamp_min(0).sqrt()
        )
        weight = weight.clamp(
            self.config.structure_min_weight, self.config.structure_max_weight
        )
        valid4 = valid[:, None]
        mean = (weight * valid4).flatten(1).sum(1) / valid4.flatten(1).sum(1).clamp_min(
            1
        )
        for _ in range(6):
            weight = (weight / mean[:, None, None, None].clamp_min(1e-8)).clamp(
                self.config.structure_min_weight, self.config.structure_max_weight
            )
            mean = (weight * valid4).flatten(1).sum(1) / valid4.flatten(1).sum(
                1
            ).clamp_min(1)
        return weight.masked_fill(~valid4, 0)

    def _valid(self, valid_range_mask, target, target_frame_index=None):
        valid = self._target_mask(valid_range_mask, target, target_frame_index).clone()
        valid[:, : int(self.config.invalid_range_rows)] = False
        return valid

    @staticmethod
    def _require_relative_intensity(target, valid):
        values = target[valid]
        if values.numel() and (
            not torch.isfinite(values).all()
            or values.min() < -1e-6
            or values.max() > 1.0 + 1e-6
        ):
            raise ValueError(
                "RaForge expects per-frame min-max normalized ra_intensity_gt in [0, 1]"
            )

    def compute_loss(
        self,
        lidar_intensity,
        lidar_flow=None,
        ra_intensity_gt=None,
        valid_range_mask=None,
        *,
        timestamps=None,
        target_frame_index=None,
    ):
        """Return the scalar training objective and its components.

        Supply LiDAR rasters shaped (B,T,H,W), optional inter-frame flow
        (B,T-1,2,H,W), and frame-relative radar targets (B,H,W) in [0,1].
        """
        if ra_intensity_gt is None or ra_intensity_gt.shape != (
            lidar_intensity.shape[0],
            *lidar_intensity.shape[-2:],
        ):
            raise ValueError(
                "ra_intensity_gt must have shape (B,H,W) aligned with the LiDAR grid"
            )
        tokens, mask, sparse, controls, feat = self._condition_and_control(
            lidar_intensity,
            lidar_flow,
            valid_range_mask,
            timestamps,
            target_frame_index,
        )
        valid = self._valid(valid_range_mask, ra_intensity_gt, target_frame_index)
        self._require_relative_intensity(ra_intensity_gt, valid)
        x0 = ra_intensity_gt
        z0 = 2 * x0[:, None] - 1
        x0_valid = x0.masked_fill(~valid, 0)
        c0 = 2 * controls["sinc_control"] - 1
        c0_diffusion = (
            c0.detach() if self.config.detach_control_in_diffusion_forward else c0
        )
        b = z0.shape[0]
        t = torch.randint(
            0, self.scheduler.config.num_train_timesteps, (b,), device=z0.device
        )
        noises = self.directional_noise(
            z0.shape,
            z0.device,
            z0.dtype,
            valid_range_mask=valid,
            directional=self.directional_noise_enabled,
        )
        xi = noises["directional_noise_combined"]
        xi_diffusion = (
            xi.detach()
            if self.config.detach_directional_noise_in_diffusion_forward
            else xi
        )
        _, state_t, zt, target = self._forward_diffusion_state(
            z0, c0_diffusion, xi_diffusion, t, valid
        )
        spatial = self._spatial_control_features(
            feat, c0_diffusion, mask, sparse, controls, valid
        )
        pred = self.denoiser(zt, c0_diffusion, mask, t, tokens, spatial)
        error = (pred - target).square()
        weights = self.structure_weights(x0_valid, controls["sinc_control"], valid)
        denom = valid.flatten(1).sum(1).clamp_min(1)
        per_unweighted = (error[:, 0] * valid).flatten(1).sum(1) / denom
        per = (error * weights).flatten(1).sum(1) / denom
        alpha = self.scheduler.alphas_cumprod.to(z0)[t]
        snr = alpha / (1 - alpha).clamp_min(1e-8)
        weight = torch.minimum(snr, snr.new_tensor(self.config.min_snr_gamma)) / (
            snr + 1
        )
        diffusion = (weight * per).mean()
        unweighted = (weight * per_unweighted).mean()
        predicted_state0, _ = self.scheduler.recover_residual_and_noise(
            state_t, pred, t
        )
        predicted_x0 = (self._affine_prediction(predicted_state0, c0_diffusion) + 1) / 2
        lidar_valid = mask.bool() & valid[:, None]
        lk = int(self.config.lidar_alignment_window)
        ck = int(self.config.control_alignment_window)
        pred_energy = F.max_pool2d(predicted_x0, lk, 1, lk // 2)
        gt_energy_l = F.max_pool2d(x0_valid[:, None], lk, 1, lk // 2)
        lidar_alignment = diffusion.new_zeros(())
        if self.config.lidar_alignment_enabled and lidar_valid.any():
            lidar_alignment = F.smooth_l1_loss(
                pred_energy[lidar_valid], gt_energy_l[lidar_valid]
            )
        control_alignment = diffusion.new_zeros(())
        if self.config.control_alignment_enabled and lidar_valid.any():
            gt_control = F.max_pool2d(x0_valid[:, None], ck, 1, ck // 2)
            control_alignment = F.smooth_l1_loss(
                controls["sinc_control"][lidar_valid], gt_control[lidar_valid]
            )
        loss = (
            diffusion
            + self.config.lidar_alignment_weight * lidar_alignment
            + self.config.control_alignment_weight * control_alignment
        )
        near = F.max_pool2d(mask, 5, 1, 2).bool() & valid[:, None]
        background = (~near) & valid[:, None]
        near_weight = weights[near].mean() if near.any() else weights.new_zeros(())
        background_weight = (
            weights[background].mean() if background.any() else weights.new_zeros(())
        )
        parts = {
            "v_loss_unweighted": unweighted,
            "v_loss_structure_weighted": diffusion,
            "loss_lidar_alignment": lidar_alignment,
            "loss_control_alignment": control_alignment,
            "mean_weight_lidar_near": near_weight,
            "mean_weight_background": background_weight,
            "loss_total": loss,
            "mean_snr_weight": weight.mean(),
        }
        return loss, parts

    @torch.no_grad()
    def sample(
        self,
        lidar_intensity,
        lidar_flow=None,
        valid_range_mask=None,
        *,
        num_inference_steps=None,
        seed=None,
        generator=None,
        return_denoising_steps=False,
        timestamps=None,
        target_frame_index=None,
    ):
        """Synthesize a reference-frame range–azimuth intensity grid from a LiDAR window.

        Provide a seed for reproducible samples, or pass a generator to advance
        an existing random stream. The output dictionary includes the clipped
        prediction (`ra_intensity`) and the learned control maps.
        """
        if generator is not None and seed is not None:
            raise ValueError("Specify only one of seed and generator")
        tokens, mask, sparse, controls, feat = self._condition_and_control(
            lidar_intensity,
            lidar_flow,
            valid_range_mask,
            timestamps,
            target_frame_index,
        )
        c0 = 2 * controls["sinc_control"] - 1
        valid = self._valid(valid_range_mask, c0[:, 0], target_frame_index)
        if generator is None:
            generator = torch.Generator(device=c0.device).manual_seed(
                int(self.config.seed if seed is None else seed)
            )
        noises = self.directional_noise(
            c0.shape,
            c0.device,
            c0.dtype,
            generator,
            valid,
            self.directional_noise_enabled,
        )
        spatial = self._spatial_control_features(
            feat, c0, mask, sparse, controls, valid
        )
        steps = (
            self.config.num_inference_steps
            if num_inference_steps is None
            else num_inference_steps
        )
        timesteps = self.scheduler.inference_timesteps(steps, c0.device)
        state_t = (
            self.scheduler.noise_coefficients.to(c0)[timesteps[0]]
            * noises["directional_noise_combined"]
        )
        initial_state = (
            c0 + state_t if self.diffusion_center_mode == "prior_centered" else state_t
        )
        history = [initial_state.clone()] if return_denoising_steps else None
        predicted_state0 = state_t
        for pos, t in enumerate(timesteps):
            batch_t = t.expand(c0.shape[0])
            zt = (
                c0 + state_t
                if self.diffusion_center_mode == "prior_centered"
                else state_t
            )
            v = self.denoiser(zt, c0, mask, batch_t, tokens, spatial)
            predicted_state0, predicted_xi = self.scheduler.recover_residual_and_noise(
                state_t, v, batch_t
            )
            if pos + 1 < len(timesteps):
                prev = timesteps[pos + 1]
                state_t = (
                    self.scheduler.signal_coefficients.to(c0)[prev] * predicted_state0
                    + self.scheduler.noise_coefficients.to(c0)[prev] * predicted_xi
                )
                if history is not None:
                    full_state = (
                        c0 + state_t
                        if self.diffusion_center_mode == "prior_centered"
                        else state_t
                    )
                    history.append(full_state.clone())
        predicted_affine = self._affine_prediction(predicted_state0, c0)
        unclipped = (predicted_affine + 1) / 2
        prediction = unclipped.clamp(0, 1)
        clipped_valid = ((unclipped < 0) | (unclipped > 1)) & valid[:, None]
        clip_fraction = clipped_valid.sum() / valid.sum().clamp_min(1)
        out = {
            "ra_intensity": prediction[:, 0],
            "ra_intensity_unclipped": unclipped[:, 0],
            "lidar_reflector_mask": mask[:, 0],
            "sparse_peak_map": sparse[:, 0],
            "sinc_control": controls["sinc_control"][:, 0],
            "control_affine": c0[:, 0],
            "predicted_pixel_residual": predicted_state0[:, 0],
            "denoising_steps": history,
            "diffusion_center_mode": self.diffusion_center_mode,
            "dense_spatial_feature": feat,
            "dense_spatial_feature_norm": feat.float().square().mean(1).sqrt(),
            "final_clip_fraction": clip_fraction,
        }
        out.update({k: v[:, 0] for k, v in controls.items() if k != "sinc_control"})
        out.update(
            {
                k: v[:, 0]
                for k, v in noises.items()
                if k.startswith("directional_noise_")
            }
        )
        return out

    def forward(self, *args, **kwargs):
        """Compute the training objective through PyTorch's module call path."""
        return self.compute_loss(*args, **kwargs)
