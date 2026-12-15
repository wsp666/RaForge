"""Reconstruct the model from a nested training configuration."""

from collections.abc import Mapping
from typing import Any

from .raforge import RaForgeModel


def build_model(config: Mapping[str, Any]) -> RaForgeModel:
    """Build from the nested experiment configuration stored in training checkpoints.

    Flat architecture dictionaries saved by Diffusers can be passed directly to
    `RaForgeModel.from_config`.
    """
    model_cfg = config["model"]
    data_cfg = config["data"]
    window_size = int(data_cfg.get("window_size", 2))
    base_channels = int(model_cfg.get("base_channels", 32))
    condition_cfg = model_cfg.get("condition_encoder", {})
    reflector_cfg = model_cfg.get("reflector_control", {})
    sinc_cfg = model_cfg.get("sinc_control", {})
    noise_cfg = model_cfg.get("directional_noise", {})
    diffusion_cfg = model_cfg.get("diffusion", {})
    unet_cfg = model_cfg.get("unet", {})
    inference_cfg = model_cfg.get("inference", {})
    spatial_cfg = model_cfg.get("spatial_control", {})
    norm_cfg = config.get("normalization", {})
    loss_cfg = config.get("loss", {})
    optimization_cfg = config.get("optimization", {})
    structure_cfg = loss_cfg.get("structure_weighted_v", {})
    lidar_alignment_cfg = loss_cfg.get("lidar_alignment", {})
    control_alignment_cfg = loss_cfg.get("control_alignment", {})
    if bool(model_cfg.get("use_stage2", False)):
        raise ValueError("RaForge requires model.use_stage2=false")
    if (
        not reflector_cfg.get("use_raw_lidar_centers", False)
        or reflector_cfg.get("manual_dilation", True)
        or reflector_cfg.get("manual_anchor_mapping", True)
    ):
        raise ValueError(
            "RaForge requires raw LiDAR centers without manual expansion or mapping"
        )
    if sinc_cfg.get("num_range_bases") != 1 or sinc_cfg.get("num_azimuth_bases") != 1:
        raise ValueError("RaForge requires exactly one global response per axis")
    for axis in ("range", "azimuth"):
        size, cap = (
            sinc_cfg.get(f"{axis}_kernel_size"),
            sinc_cfg.get(f"maximum_{axis}_kernel_size"),
        )
        if size is None or cap is None or int(size) > int(cap):
            raise ValueError(
                f"{axis} kernel size must be profile-derived and within its safety cap"
            )
    if not sinc_cfg.get("global_background", False) or not sinc_cfg.get(
        "center_preserving", False
    ):
        raise ValueError(
            "RaForge requires global background and center-preserving control"
        )
    if not noise_cfg.get("share_sinc_shape_parameters", False) or noise_cfg.get(
        "per_sample_normalization", True
    ):
        raise ValueError(
            "directional noise must share response shapes and forbid per-sample normalization"
        )
    if noise_cfg.get("padding_mode") != "reflect":
        raise ValueError("directional noise requires reflect padding")
    if (
        not diffusion_cfg.get("image_space", False)
        or diffusion_cfg.get("domain") != "affine_minus_one_to_one"
    ):
        raise ValueError("RaForge requires full-resolution affine pixel space")
    if (
        not diffusion_cfg.get("control_directed_mean", False)
        or diffusion_cfg.get("terminal_state") != "control_plus_directional_noise"
    ):
        raise ValueError(
            "RaForge requires a control-directed mean and control-plus-directional-noise terminal state"
        )
    if not norm_cfg.get("normalize_ra_intensity", False):
        raise ValueError("RaForge requires per-frame RA intensity normalization")
    if not norm_cfg.get("per_frame_minmax", False):
        raise ValueError("RaForge requires per-frame min-max RA intensity targets")
    if not inference_cfg.get("deterministic", False):
        raise ValueError("RaForge requires deterministic seeded inference")
    required_spatial = (
        "use_dense_lidar_feature",
        "use_sinc_control",
        "use_sparse_peak_map",
        "use_raw_lidar_mask",
    )
    if not spatial_cfg.get("enabled", False) or not all(
        spatial_cfg.get(key, False) for key in required_spatial
    ):
        raise ValueError(
            "RaForge spatial control requires all aligned LiDAR/control inputs"
        )
    if not structure_cfg.get("enabled", False) or not structure_cfg.get(
        "normalize_valid_mean", False
    ):
        raise ValueError(
            "RaForge requires valid-mean-normalized structure-weighted v-loss"
        )
    if (
        int(unet_cfg.get("in_channels", 3)) != 3
        or int(unet_cfg.get("out_channels", 1)) != 1
    ):
        raise ValueError(
            "pixel-space RaForge UNet requires in_channels=3/out_channels=1"
        )
    condition_dim = int(condition_cfg.get("condition_dim", 256))
    if int(unet_cfg.get("cross_attention_dim", condition_dim)) != condition_dim:
        raise ValueError(
            "unet.cross_attention_dim must match condition_encoder.condition_dim"
        )
    return RaForgeModel(
        sample_size=model_cfg.get("input_size", [128, 128]),
        window_size=window_size,
        base_channels=base_channels,
        output_mode=model_cfg.get("output_mode", "intensity_only"),
        condition_dim=condition_dim,
        spatial_embed_dims=condition_cfg.get("spatial_embed_dims", [128, 256, 384]),
        spatial_depths=condition_cfg.get("spatial_depths", [1, 1, 1]),
        spatial_num_heads=condition_cfg.get("spatial_num_heads", [4, 8, 12]),
        motion_source=condition_cfg.get("motion_source", "external_flow"),
        ra_motion_mode=condition_cfg.get("ra_motion_mode", "legacy_feature_flow"),
        reflector_hidden_channels=reflector_cfg.get("hidden_channels", 64),
        predict_visibility=reflector_cfg.get("predict_visibility", True),
        range_kernel_size=sinc_cfg.get("range_kernel_size"),
        azimuth_kernel_size=sinc_cfg.get("azimuth_kernel_size"),
        range_width=sinc_cfg.get("range_width_init"),
        azimuth_width=sinc_cfg.get("azimuth_width_init"),
        range_decay=sinc_cfg.get("range_decay_init"),
        azimuth_decay=sinc_cfg.get("azimuth_decay_init"),
        exponent=sinc_cfg.get("exponent_init", 2.0),
        parameter_bounds=sinc_cfg.get("parameter_bounds"),
        gamma_range_max=sinc_cfg.get("gamma_range_max", 1.0),
        gamma_azimuth_max=sinc_cfg.get("gamma_azimuth_max", 1.0),
        gamma_coupled_max=sinc_cfg.get("gamma_coupled_max", 0.5),
        directional_energies=(
            noise_cfg.get("range_energy_init", 0.4),
            noise_cfg.get("azimuth_energy_init", 0.4),
            noise_cfg.get("white_energy_init", 0.2),
        ),
        white_energy_min=noise_cfg.get("white_energy_min", 0.15),
        block_out_channels=unet_cfg.get("block_out_channels", [64, 128, 192, 256]),
        layers_per_block=unet_cfg.get("layers_per_block", 2),
        attention_head_dim=unet_cfg.get("attention_head_dim", 8),
        norm_num_groups=unet_cfg.get("norm_num_groups", 8),
        num_train_timesteps=diffusion_cfg.get("num_train_timesteps", 100),
        beta_schedule=diffusion_cfg.get("beta_schedule", "squaredcos_cap_v2"),
        prediction_type=diffusion_cfg.get("prediction_type", "v_prediction"),
        num_inference_steps=inference_cfg.get("num_inference_steps", 16),
        eta=inference_cfg.get("eta", 0.0),
        deterministic=inference_cfg.get("deterministic", True),
        seed=inference_cfg.get("seed", 0),
        min_snr_gamma=loss_cfg.get("min_snr_gamma", 5.0),
        invalid_range_rows=data_cfg.get("invalid_range_rows", 6),
        peak_loss_enabled=loss_cfg.get("peak", {}).get("enabled", False),
        peak_loss_weight=loss_cfg.get("peak", {}).get("weight", 0.01),
        ablation_mode=config.get("ablation", {}).get("mode", "full_model"),
        response_prior_mode=config.get("ablation", {}).get("response_prior_mode"),
        diffusion_center_mode=config.get("ablation", {}).get("diffusion_center_mode"),
        directional_noise_enabled=config.get("ablation", {}).get("directional_noise"),
        spatial_control_enabled=spatial_cfg.get("enabled", True),
        spatial_projected_input_channels=spatial_cfg.get(
            "projected_input_channels", 32
        ),
        spatial_pyramid_channels=spatial_cfg.get(
            "pyramid_channels", [32, 64, 128, 192]
        ),
        spatial_injection_gain_init=spatial_cfg.get("injection_gain_init", 0.1),
        inject_down_blocks=spatial_cfg.get("inject_down_blocks", True),
        inject_mid_block=spatial_cfg.get("inject_mid_block", True),
        structure_gt_weight=structure_cfg.get("gt_energy_weight", 4.0),
        structure_control_weight=structure_cfg.get("control_energy_weight", 2.0),
        structure_pooling_kernel=structure_cfg.get("pooling_kernel", 5),
        structure_min_weight=structure_cfg.get("min_weight", 0.5),
        structure_max_weight=structure_cfg.get("max_weight", 5.0),
        lidar_alignment_enabled=lidar_alignment_cfg.get("enabled", True),
        lidar_alignment_weight=lidar_alignment_cfg.get("weight", 0.05),
        lidar_alignment_window=lidar_alignment_cfg.get("local_window", 5),
        control_alignment_enabled=control_alignment_cfg.get("enabled", True),
        control_alignment_weight=control_alignment_cfg.get("weight", 0.02),
        control_alignment_window=control_alignment_cfg.get("local_window", 5),
        detach_control_in_diffusion_forward=optimization_cfg.get(
            "detach_control_in_diffusion_forward", True
        ),
        detach_directional_noise_in_diffusion_forward=optimization_cfg.get(
            "detach_directional_noise_in_diffusion_forward", True
        ),
        train_directional_noise_energy=optimization_cfg.get(
            "train_directional_noise_energy", False
        ),
    )
