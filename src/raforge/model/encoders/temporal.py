from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .fusion import InterFrameFusionOutput, InterFrameTransformerFusion
from .motion import MotionTokenGenerator
from .spatial import HierarchicalLidarTransformer


class TemporalWindowEncoder(nn.Module):
    """Fuse LiDAR patch tokens across time and project them onto the reference grid."""

    def __init__(
        self,
        base_channels: int = 64,
        spatial_patch_size: int = 4,
        spatial_embed_dims: tuple[int, int, int] = (128, 256, 384),
        spatial_depths: tuple[int, int, int] = (1, 1, 1),
        spatial_num_heads: tuple[int, int, int] = (4, 8, 12),
        spatial_window_size: int = 8,
        spatial_mlp_ratio: float = 4.0,
        motion_source: str = "external_flow",
        motion_depths: tuple[int, int] = (1, 1),
        motion_num_heads: tuple[int, int] = (4, 8),
        motion_learned_num_heads: int = 8,
        target_frame: str = "last",
        inter_frame_num_heads: int = 8,
        inter_frame_return_attention: bool = False,
        ra_motion_mode: str = "legacy_feature_flow",
    ):
        super().__init__()
        self.motion_source = motion_source
        self.ra_motion_mode = ra_motion_mode
        if self.ra_motion_mode not in {"no_flow", "legacy_feature_flow"}:
            raise ValueError(f"unsupported ra_motion_mode={self.ra_motion_mode!r}")
        self.target_frame = target_frame
        self.spatial = HierarchicalLidarTransformer(
            patch_size=spatial_patch_size,
            embed_dims=spatial_embed_dims,
            depths=spatial_depths,
            num_heads=spatial_num_heads,
            window_size=spatial_window_size,
            mlp_ratio=spatial_mlp_ratio,
        )
        self.motion = MotionTokenGenerator(
            source=motion_source,
            patch_size=spatial_patch_size,
            flow_embed_dims=(spatial_embed_dims[0], spatial_embed_dims[1]),
            flow_depths=motion_depths,
            flow_num_heads=motion_num_heads,
            window_size=spatial_window_size,
            mlp_ratio=spatial_mlp_ratio,
            learned_num_heads=motion_learned_num_heads,
        )
        # Present in the trained state dictionary alongside the token projection.
        self.motion_projection = nn.Sequential(
            nn.LayerNorm(spatial_embed_dims[1]),
            nn.Linear(spatial_embed_dims[1], base_channels),
        )
        self.inter_frame = InterFrameTransformerFusion(
            dim=spatial_embed_dims[1],
            num_heads=inter_frame_num_heads,
            mlp_ratio=spatial_mlp_ratio,
            target_frame=target_frame,
            return_attention_summary=inter_frame_return_attention,
        )
        self.temporal_projection = nn.Sequential(
            nn.LayerNorm(spatial_embed_dims[1]),
            nn.Linear(spatial_embed_dims[1], base_channels),
        )

    def forward(
        self,
        intensity: torch.Tensor,
        flow: torch.Tensor | None = None,
        valid_range_mask: torch.Tensor | None = None,
        timestamps: torch.Tensor | None = None,
        target_frame_index: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, InterFrameFusionOutput]:
        if intensity.ndim != 4:
            raise ValueError(
                f"lidar_intensity must have shape (B,T,H,W), got {tuple(intensity.shape)}"
            )
        b, t, h, w = intensity.shape
        stride = 4 * self.spatial.patch_size  # two 2x patch-merging stages
        if b < 1 or t < 2 or min(h, w) < stride or h % stride or w % stride:
            raise ValueError(
                f"LiDAR windows require B >= 1, T >= 2 and positive spatial dimensions divisible by {stride}"
            )
        spatial = self.spatial(intensity, valid_range_mask=valid_range_mask)
        use_motion = self.ra_motion_mode == "legacy_feature_flow"
        if use_motion:
            if self.motion_source == "external_flow" and (
                flow is None
                or flow.shape not in {(b, t - 1, 2, h, w), (b, t - 1, h, w, 2)}
            ):
                raise ValueError(
                    f"lidar_flow must have shape {(b, t - 1, 2, h, w)} or {(b, t - 1, h, w, 2)} for external flow"
                )
            motion = self.motion(
                lidar_flow=flow,
                spatial_tokens_stage1=spatial.f1_seq,
                grid1=spatial.grid1,
                reference_index=target_frame_index,
                source=self.motion_source,
            ).motion_tokens_stage1
        else:
            motion = spatial.f1_seq.new_zeros(
                b, t - 1, spatial.f1_seq.shape[2], spatial.f1_seq.shape[3]
            )
        fused = self.inter_frame(
            spatial_tokens_stage1=spatial.f1_seq,
            motion_tokens_stage1=motion,
            timestamps=timestamps,
            target_frame_index=target_frame_index,
            use_motion_tokens=use_motion,
        )
        features = self.temporal_projection(fused.temporal_tokens)
        features = features.transpose(1, 2).reshape(b, -1, *spatial.grid1)
        return F.interpolate(
            features, size=(h, w), mode="bilinear", align_corners=False
        ), fused
