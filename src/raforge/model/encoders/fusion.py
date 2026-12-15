from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class InterFrameFusionOutput:
    reference_tokens: torch.Tensor
    temporal_tokens: torch.Tensor
    motion_tokens: torch.Tensor
    temporal_attention_summary: torch.Tensor | None = None
    target_frame_index: torch.Tensor | None = None


def neighbor_frames(sequence: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Select all frames except each batch item's reference, preserving time order."""
    batch, frames = sequence.shape[:2]
    columns = torch.arange(frames - 1, device=sequence.device)[None, :]
    indices = columns + (columns >= reference[:, None]).long()
    rows = torch.arange(batch, device=sequence.device)[:, None]
    return sequence[rows, indices]


class TimeMLP(nn.Module):
    def __init__(self, dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, delta_t: torch.Tensor) -> torch.Tensor:
        return self.net(delta_t.unsqueeze(-1))


class TokenTransformerBlock(nn.Module):
    def __init__(self, dim: int = 256, num_heads: int = 8, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn, _ = self.attn(
            self.norm1(x), self.norm1(x), self.norm1(x), need_weights=False
        )
        x = x + attn
        return x + self.ffn(self.norm2(x))


class InterFrameTransformerFusion(nn.Module):
    def __init__(
        self,
        dim: int = 256,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        target_frame: str = "last",
        max_frames: int = 16,
        return_attention_summary: bool = False,
    ):
        super().__init__()
        if target_frame not in {"last", "center"}:
            raise ValueError(
                f"target_frame must be 'last' or 'center', got {target_frame!r}"
            )
        self.dim = dim
        self.target_frame = target_frame
        self.return_attention_summary = return_attention_summary
        self.neighbor_projection = nn.Linear(dim, dim)
        self.motion_projection = nn.Linear(dim, dim)
        self.time_mlp = TimeMLP(dim)
        self.frame_index_embedding = nn.Embedding(max_frames, dim)
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.cross_attention = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.refine = nn.ModuleList(
            [
                TokenTransformerBlock(dim, num_heads, mlp_ratio),
                TokenTransformerBlock(dim, num_heads, mlp_ratio),
            ]
        )

    def _target_indices(
        self,
        b: int,
        t: int,
        device: torch.device,
        target_frame_index: torch.Tensor | None,
    ) -> torch.Tensor:
        if target_frame_index is not None:
            index = target_frame_index.to(device=device, dtype=torch.long)
            if index.shape != (b,):
                raise ValueError(
                    f"target_frame_index must be (B,), got {tuple(index.shape)}"
                )
            if (index < 0).any() or (index >= t).any():
                raise ValueError(f"target_frame_index values must be in [0,{t - 1}]")
            return index
        value = t - 1 if self.target_frame == "last" else t // 2
        return torch.full((b,), value, device=device, dtype=torch.long)

    def _neighbor_time_embedding(
        self,
        timestamps: torch.Tensor | None,
        b: int,
        t: int,
        n: int,
        target_index: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if timestamps is not None:
            if timestamps.shape != (b, t):
                raise ValueError(
                    f"timestamps must be (B,T), got {tuple(timestamps.shape)}"
                )
            stamps = timestamps.to(device=device, dtype=dtype)
            ref = stamps.gather(1, target_index[:, None])
            delta = stamps - ref
            embeddings = self.time_mlp(delta)
        else:
            if t > self.frame_index_embedding.num_embeddings:
                raise ValueError(
                    f"Supply timestamps for more than {self.frame_index_embedding.num_embeddings} input frames"
                )
            frame_ids = torch.arange(t, device=device).unsqueeze(0).expand(b, -1)
            embeddings = self.frame_index_embedding(frame_ids)
        neighbor_time = neighbor_frames(embeddings, target_index)
        return (
            neighbor_time[:, :, None, :]
            .expand(-1, -1, n, -1)
            .reshape(b, (t - 1) * n, -1)
        )

    def forward(
        self,
        spatial_tokens_stage1: torch.Tensor,
        motion_tokens_stage1: torch.Tensor,
        timestamps: torch.Tensor | None = None,
        target_frame_index: torch.Tensor | None = None,
        use_motion_tokens: bool = True,
    ) -> InterFrameFusionOutput:
        if spatial_tokens_stage1.ndim != 4:
            raise ValueError(
                f"spatial_tokens_stage1 must be (B,T,N1,C), got {tuple(spatial_tokens_stage1.shape)}"
            )
        if motion_tokens_stage1.ndim != 4:
            raise ValueError(
                f"motion_tokens_stage1 must be (B,T-1,N1,C), got {tuple(motion_tokens_stage1.shape)}"
            )
        b, t, n, c = spatial_tokens_stage1.shape
        if c != self.dim:
            raise ValueError(f"Expected spatial token dim {self.dim}, got {c}")
        if motion_tokens_stage1.shape != (b, t - 1, n, c):
            raise ValueError(
                f"motion_tokens_stage1 must be {(b, t - 1, n, c)}, got {tuple(motion_tokens_stage1.shape)}"
            )
        if t < 2:
            raise ValueError("inter-frame fusion requires T >= 2")
        target_index = self._target_indices(
            b, t, spatial_tokens_stage1.device, target_frame_index
        )
        batch_idx = torch.arange(b, device=spatial_tokens_stage1.device)
        reference_tokens = spatial_tokens_stage1[batch_idx, target_index]
        neighbor_tokens = neighbor_frames(spatial_tokens_stage1, target_index)
        neighbor_context = neighbor_tokens.reshape(b, (t - 1) * n, c)
        motion_context = motion_tokens_stage1.reshape(b, (t - 1) * n, c)
        time_context = self._neighbor_time_embedding(
            timestamps,
            b,
            t,
            n,
            target_index,
            spatial_tokens_stage1.device,
            spatial_tokens_stage1.dtype,
        )
        temporal_context = self.neighbor_projection(neighbor_context) + time_context
        if use_motion_tokens:
            temporal_context = temporal_context + self.motion_projection(motion_context)
        query = self.norm_q(reference_tokens)
        key_value = self.norm_kv(temporal_context)
        attended, weights = self.cross_attention(
            query,
            key_value,
            key_value,
            need_weights=self.return_attention_summary,
            average_attn_weights=True,
        )
        temporal_tokens = reference_tokens + attended
        for block in self.refine:
            temporal_tokens = block(temporal_tokens)
        summary = None
        if weights is not None:
            summary = weights.view(b, n, t - 1, n).mean(dim=1)
        return InterFrameFusionOutput(
            reference_tokens=reference_tokens,
            temporal_tokens=temporal_tokens,
            motion_tokens=motion_tokens_stage1,
            temporal_attention_summary=summary,
            target_frame_index=target_index,
        )
