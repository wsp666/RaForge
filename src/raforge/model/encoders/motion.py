from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import torch
from torch import nn

from .fusion import neighbor_frames
from .spatial import PatchMerging, SwinBlock


@dataclass(frozen=True)
class MotionTokenOutput:
    motion_tokens_stage1: torch.Tensor
    flow_confidence: torch.Tensor | None = None
    learned_flow: torch.Tensor | None = None


class FlowPatchEmbed(nn.Module):
    def __init__(self, patch_size: int = 4, embed_dim: int = 128):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(2, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, flow: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        x = self.proj(flow)
        grid = x.shape[-2:]
        x = x.flatten(2).transpose(1, 2)
        return self.norm(x), grid


class ExternalFlowTokenEncoder(nn.Module):
    def __init__(
        self,
        patch_size: int = 4,
        embed_dims: tuple[int, int] = (128, 256),
        depths: tuple[int, int] = (2, 2),
        num_heads: tuple[int, int] = (4, 8),
        window_size: int = 8,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()
        self.patch_embed = FlowPatchEmbed(patch_size, embed_dims[0])
        self.stage0 = self._make_stage(
            embed_dims[0], depths[0], num_heads[0], window_size, mlp_ratio
        )
        self.merge0 = PatchMerging(embed_dims[0], embed_dims[1])
        self.stage1 = self._make_stage(
            embed_dims[1], depths[1], num_heads[1], window_size, mlp_ratio
        )
        self.confidence_head = nn.Sequential(
            nn.LayerNorm(embed_dims[1]), nn.Linear(embed_dims[1], 1), nn.Sigmoid()
        )

    @staticmethod
    def _make_stage(
        dim: int, depth: int, num_heads: int, window_size: int, mlp_ratio: float
    ) -> nn.ModuleList:
        blocks = []
        for block_idx in range(depth):
            shift = 0 if block_idx % 2 == 0 else window_size // 2
            blocks.append(
                SwinBlock(
                    dim,
                    (window_size * 2, window_size * 2),
                    num_heads,
                    window_size,
                    shift,
                    mlp_ratio,
                )
            )
        return nn.ModuleList(blocks)

    def forward(self, lidar_flow: torch.Tensor) -> MotionTokenOutput:
        if lidar_flow.ndim == 5 and lidar_flow.shape[-1] == 2:
            flow = lidar_flow.permute(0, 1, 4, 2, 3).contiguous()
        elif lidar_flow.ndim == 5 and lidar_flow.shape[2] == 2:
            flow = lidar_flow
        else:
            raise ValueError(
                "external_flow expects lidar_flow with shape (B,T-1,H,W,2) or (B,T-1,2,H,W)"
            )
        b, tm1, channels, h, w = flow.shape
        if channels != 2:
            raise ValueError(
                f"external_flow expects exactly 2 flow channels, got {channels}"
            )
        if h % 8 or w % 8:
            raise ValueError(
                f"external_flow requires H and W divisible by 8, got {(h, w)}"
            )
        flat = flow.reshape(b * tm1, 2, h, w)
        tokens, grid0 = self.patch_embed(flat)
        mask = torch.ones(tokens.shape[:2], device=tokens.device, dtype=torch.bool)
        for block in self.stage0:
            tokens = block(tokens, mask, grid0)
        tokens, grid1, mask = self.merge0(tokens, grid0, mask)
        for block in self.stage1:
            tokens = block(tokens, mask, grid1)
        confidence = self.confidence_head(tokens)
        return MotionTokenOutput(
            motion_tokens_stage1=tokens.view(b, tm1, -1, tokens.shape[-1]),
            flow_confidence=confidence.view(b, tm1, -1, 1),
        )


class LearnedFlowTokenEncoder(nn.Module):
    def __init__(
        self,
        dim: int = 256,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        predict_coarse_flow: bool = True,
    ):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm_out = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim),
        )
        self.confidence_head = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, 1), nn.Sigmoid()
        )
        self.flow_head = nn.Linear(dim, 2) if predict_coarse_flow else None

    def forward(
        self,
        spatial_tokens_stage1: torch.Tensor,
        grid1: tuple[int, int],
        reference_index: torch.Tensor | None = None,
    ) -> MotionTokenOutput:
        if spatial_tokens_stage1.ndim != 4:
            raise ValueError(
                f"learned_flow expects spatial Stage-1 tokens (B,T,N1,C1), got {tuple(spatial_tokens_stage1.shape)}"
            )
        b, t, n, c = spatial_tokens_stage1.shape
        if t < 2:
            raise ValueError(
                "learned_flow requires multi-frame lidar_intensity with T >= 2"
            )
        if n != grid1[0] * grid1[1]:
            raise ValueError(f"grid1={grid1} is incompatible with N1={n}")
        if reference_index is None:
            reference_index = torch.full(
                (b,), t - 1, device=spatial_tokens_stage1.device, dtype=torch.long
            )
        if reference_index.shape != (b,):
            raise ValueError(
                f"reference_index must be (B,), got {tuple(reference_index.shape)}"
            )
        batch_idx = torch.arange(b, device=spatial_tokens_stage1.device)
        reference = spatial_tokens_stage1[batch_idx, reference_index]
        neighbors = neighbor_frames(spatial_tokens_stage1, reference_index)
        q = (
            self.norm_q(reference)
            .unsqueeze(1)
            .expand(-1, t - 1, -1, -1)
            .reshape(b * (t - 1), n, c)
        )
        kv = self.norm_kv(neighbors).reshape(b * (t - 1), n, c)
        attended, _ = self.cross_attn(q, kv, kv, need_weights=False)
        motion = q + attended
        motion = motion + self.ffn(self.norm_out(motion))
        confidence = self.confidence_head(motion)
        learned_flow = None
        if self.flow_head is not None:
            coarse = (
                self.flow_head(motion)
                .transpose(1, 2)
                .reshape(b, t - 1, 2, grid1[0], grid1[1])
            )
            learned_flow = coarse
        return MotionTokenOutput(
            motion_tokens_stage1=motion.view(b, t - 1, n, c),
            flow_confidence=confidence.view(b, t - 1, n, 1),
            learned_flow=learned_flow,
        )


class MotionTokenGenerator(nn.Module):
    VALID_SOURCES: ClassVar[set[str]] = {"external_flow", "learned_flow"}

    def __init__(
        self,
        source: str = "external_flow",
        patch_size: int = 4,
        flow_embed_dims: tuple[int, int] = (128, 256),
        flow_depths: tuple[int, int] = (2, 2),
        flow_num_heads: tuple[int, int] = (4, 8),
        window_size: int = 8,
        mlp_ratio: float = 4.0,
        learned_num_heads: int = 8,
        predict_coarse_flow: bool = True,
    ):
        super().__init__()
        if source not in self.VALID_SOURCES:
            raise ValueError(
                f"motion source must be one of {sorted(self.VALID_SOURCES)}, got {source!r}"
            )
        self.source = source
        self.external_flow = ExternalFlowTokenEncoder(
            patch_size=patch_size,
            embed_dims=flow_embed_dims,
            depths=flow_depths,
            num_heads=flow_num_heads,
            window_size=window_size,
            mlp_ratio=mlp_ratio,
        )
        self.learned_flow = LearnedFlowTokenEncoder(
            dim=flow_embed_dims[1],
            num_heads=learned_num_heads,
            mlp_ratio=mlp_ratio,
            predict_coarse_flow=predict_coarse_flow,
        )

    def forward(
        self,
        lidar_flow: torch.Tensor | None = None,
        spatial_tokens_stage1: torch.Tensor | None = None,
        grid1: tuple[int, int] | None = None,
        reference_index: torch.Tensor | None = None,
        source: str | None = None,
    ) -> MotionTokenOutput:
        active_source = self.source if source is None else source
        if active_source not in self.VALID_SOURCES:
            raise ValueError(
                f"motion_source must be one of {sorted(self.VALID_SOURCES)}, got {active_source!r}"
            )
        if active_source == "external_flow":
            if lidar_flow is None:
                raise ValueError(
                    "motion_source='external_flow' requires lidar_flow; missing flow is not replaced with zeros"
                )
            return self.external_flow(lidar_flow)
        if lidar_flow is not None:
            raise ValueError("motion_source='learned_flow' requires lidar_flow=None")
        if spatial_tokens_stage1 is None or grid1 is None:
            raise ValueError(
                "motion_source='learned_flow' requires Stage-1 LiDAR spatial tokens and grid1"
            )
        return self.learned_flow(spatial_tokens_stage1, grid1, reference_index)
