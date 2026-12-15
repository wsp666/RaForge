from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class HierarchicalLidarOutput:
    f0_seq: torch.Tensor
    f1_seq: torch.Tensor
    f2_seq: torch.Tensor
    mask0: torch.Tensor
    mask1: torch.Tensor
    mask2: torch.Tensor
    grid0: tuple[int, int]
    grid1: tuple[int, int]
    grid2: tuple[int, int]


def _to_2tuple(value: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(value, tuple):
        return value
    return value, value


def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    b, h, w, c = x.shape
    x = x.view(b, h // window_size, window_size, w // window_size, window_size, c)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(-1, window_size * window_size, c)


def window_reverse(
    windows: torch.Tensor, window_size: int, h: int, w: int
) -> torch.Tensor:
    b = windows.shape[0] // ((h // window_size) * (w // window_size))
    x = windows.view(
        b, h // window_size, w // window_size, window_size, window_size, -1
    )
    return x.permute(0, 1, 3, 2, 4, 5).reshape(b, h, w, -1)


class PatchEmbed(nn.Module):
    def __init__(self, patch_size: int = 4, embed_dim: int = 128):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(1, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        x = self.proj(x)
        h, w = x.shape[-2:]
        x = x.flatten(2).transpose(1, 2)
        return self.norm(x), (h, w)


class WindowAttention(nn.Module):
    def __init__(self, dim: int, window_size: int, num_heads: int):
        super().__init__()
        self.dim = dim
        self.window_size = _to_2tuple(window_size)
        self.base_window_size = self.window_size
        self.num_heads = num_heads
        if num_heads <= 0 or dim < 1 or dim % num_heads:
            raise ValueError(
                "Attention dimension must be positive and divisible by num_heads"
            )
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5
        size = (2 * self.window_size[0] - 1) * (2 * self.window_size[1] - 1)
        self.relative_position_bias_table = nn.Parameter(torch.zeros(size, num_heads))

        self.register_buffer(
            "relative_position_index",
            self._relative_position_index(self.window_size),
            persistent=False,
        )

        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

    def _relative_position_index(
        self, window_size: tuple[int, int], device=None
    ) -> torch.Tensor:
        coords_h = torch.arange(window_size[0], device=device)
        coords_w = torch.arange(window_size[1], device=device)
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.base_window_size[0] - 1
        relative_coords[:, :, 1] += self.base_window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.base_window_size[1] - 1
        return relative_coords.sum(-1)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
        window_size: int | None = None,
    ) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q * self.scale) @ k.transpose(-2, -1)
        size = self.base_window_size if window_size is None else _to_2tuple(window_size)
        index = (
            self.relative_position_index
            if size == self.base_window_size
            else self._relative_position_index(size, x.device)
        )
        bias = self.relative_position_bias_table[index.reshape(-1)]
        bias = bias.reshape(n, n, -1).permute(2, 0, 1)
        attn = attn + bias.unsqueeze(0)
        if attn_mask is not None:
            nw = attn_mask.shape[0]
            attn = attn.view(b // nw, nw, self.num_heads, n, n)
            attn = attn + attn_mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, n, n)
        if key_padding_mask is not None:
            invalid = ~key_padding_mask[:, None, None, :]
            attn = attn.masked_fill(invalid, torch.finfo(attn.dtype).min)
        attn = torch.softmax(attn, dim=-1)
        if key_padding_mask is not None:
            attn = attn.masked_fill(invalid, 0.0)
            denom = attn.sum(dim=-1, keepdim=True).clamp_min(
                torch.finfo(attn.dtype).eps
            )
            attn = attn / denom
        x = (attn @ v).transpose(1, 2).reshape(b, n, c)
        x = self.proj(x)
        if key_padding_mask is not None:
            x = x * key_padding_mask.unsqueeze(-1).to(dtype=x.dtype)
        return x


class Mlp(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SwinBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        input_resolution: tuple[int, int],
        num_heads: int,
        window_size: int = 8,
        shift_size: int = 0,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.base_window_size = window_size
        self.base_shift_size = shift_size
        self.window_size = (
            min(window_size, input_resolution[0], input_resolution[1])
            if min(input_resolution) > 0
            else window_size
        )
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, self.window_size, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, mlp_ratio)

    @staticmethod
    def _make_shift_mask(
        h: int,
        w: int,
        window: int,
        shift: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        img_mask = torch.zeros((1, h, w, 1), device=device, dtype=dtype)
        h_slices = w_slices = (
            slice(0, -window),
            slice(-window, -shift),
            slice(-shift, None),
        )
        count = 0
        for hs in h_slices:
            for ws in w_slices:
                img_mask[:, hs, ws, :] = count
                count += 1
        mask_windows = window_partition(img_mask, window).squeeze(-1)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        return attn_mask.masked_fill(attn_mask != 0, float("-inf")).masked_fill(
            attn_mask == 0, 0.0
        )

    def forward(
        self,
        x: torch.Tensor,
        token_valid_mask: torch.Tensor | None = None,
        input_resolution: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        h, w = self.input_resolution if input_resolution is None else input_resolution
        b, n, c = x.shape
        if n != h * w:
            raise ValueError(f"Expected {h * w} tokens for grid {(h, w)}, got {n}")
        window = min(self.base_window_size, h, w)
        shift = 0 if min(h, w) <= window else min(self.base_shift_size, window // 2)
        shortcut = x
        x = self.norm1(x).reshape(b, h, w, c)
        valid = (
            None if token_valid_mask is None else token_valid_mask.reshape(b, h, w, 1)
        )
        # Boundary windows on rectangular sensor grids may contain fewer tokens.
        bottom, right = -h % window, -w % window
        if bottom or right:
            if valid is None:
                valid = torch.ones((b, h, w, 1), device=x.device, dtype=torch.bool)
            padding = (0, 0, 0, right, 0, bottom)
            x = F.pad(x, padding)
            valid = F.pad(valid, padding, value=False)
        attn_mask = None
        if shift:
            x = torch.roll(x, (-shift, -shift), dims=(1, 2))
            if valid is not None:
                valid = torch.roll(valid, (-shift, -shift), dims=(1, 2))
            attn_mask = self._make_shift_mask(
                h + bottom, w + right, window, shift, x.device, x.dtype
            )
        valid_windows = (
            None if valid is None else window_partition(valid, window).squeeze(-1)
        )
        windows = self.attn(
            window_partition(x, window), attn_mask, valid_windows, window
        )
        x = window_reverse(windows, window, h + bottom, w + right)
        if shift:
            x = torch.roll(x, (shift, shift), dims=(1, 2))
        x = x[:, :h, :w].reshape(b, n, c)
        x = shortcut + x
        if token_valid_mask is not None:
            x = x * token_valid_mask.unsqueeze(-1).to(dtype=x.dtype)
        x = x + self.mlp(self.norm2(x))
        if token_valid_mask is not None:
            x = x * token_valid_mask.unsqueeze(-1).to(dtype=x.dtype)
        return x


class PatchMerging(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.reduction = nn.Linear(input_dim * 4, output_dim, bias=False)
        self.norm = nn.LayerNorm(input_dim * 4)

    def forward(
        self, x: torch.Tensor, grid: tuple[int, int], token_valid_mask: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[int, int], torch.Tensor]:
        h, w = grid
        if h % 2 or w % 2:
            raise ValueError(f"PatchMerging requires even grid dimensions, got {grid}")
        b, _, c = x.shape
        x = x.view(b, h, w, c)
        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], dim=-1).view(b, -1, 4 * c)
        mask = token_valid_mask.view(b, h, w)
        merged_mask = (
            mask[:, 0::2, 0::2]
            | mask[:, 1::2, 0::2]
            | mask[:, 0::2, 1::2]
            | mask[:, 1::2, 1::2]
        ).reshape(b, -1)
        x = self.reduction(self.norm(x))
        x = x * merged_mask.unsqueeze(-1).to(dtype=x.dtype)
        return x, (h // 2, w // 2), merged_mask


class HierarchicalLidarTransformer(nn.Module):
    def __init__(
        self,
        patch_size: int = 4,
        embed_dims: tuple[int, int, int] = (128, 256, 384),
        depths: tuple[int, int, int] = (2, 4, 4),
        num_heads: tuple[int, int, int] = (4, 8, 12),
        window_size: int = 8,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.embed_dims = embed_dims
        self.window_size = window_size
        self.patch_embed = PatchEmbed(patch_size, embed_dims[0])
        self.depths = depths
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.stage0 = self._make_stage(
            embed_dims[0], depths[0], num_heads[0], window_size, mlp_ratio
        )
        self.stage1 = self._make_stage(
            embed_dims[1], depths[1], num_heads[1], window_size, mlp_ratio
        )
        self.stage2 = self._make_stage(
            embed_dims[2], depths[2], num_heads[2], window_size, mlp_ratio
        )
        self.merge0 = PatchMerging(embed_dims[0], embed_dims[1])
        self.merge1 = PatchMerging(embed_dims[1], embed_dims[2])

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

    @staticmethod
    def _normalize_intensity(lidar_intensity: torch.Tensor) -> torch.Tensor:
        if lidar_intensity.ndim == 4:
            return lidar_intensity.unsqueeze(2)
        if lidar_intensity.ndim == 5 and lidar_intensity.shape[2] == 1:
            return lidar_intensity
        raise ValueError(
            f"lidar_intensity must be (B,T,H,W) or (B,T,1,H,W), got {tuple(lidar_intensity.shape)}"
        )

    def _pixel_mask(
        self, x: torch.Tensor, valid_range_mask: torch.Tensor | None
    ) -> torch.Tensor:
        b, t, _, h, w = x.shape
        if valid_range_mask is None:
            return torch.ones(b, t, 1, h, w, device=x.device, dtype=torch.bool)
        mask = valid_range_mask.to(device=x.device, dtype=torch.bool)
        if mask.ndim == 2:
            mask = mask.view(1, 1, 1, h, w).expand(b, t, 1, h, w)
        elif mask.ndim == 3:
            mask = mask[:, None, None].expand(b, t, 1, h, w)
        elif mask.ndim == 4:
            mask = mask[:, :, None]
        elif mask.ndim == 5 and mask.shape[2] == 1:
            pass
        else:
            raise ValueError(
                f"valid_range_mask must broadcast to (B,T,1,H,W), got {tuple(mask.shape)}"
            )
        if mask.shape != (b, t, 1, h, w):
            raise ValueError(
                f"valid_range_mask must broadcast to {(b, t, 1, h, w)}, got {tuple(mask.shape)}"
            )
        return mask

    def _token_mask(
        self, pixel_valid_mask: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[int, int]]:
        pooled = F.max_pool2d(
            pixel_valid_mask.flatten(0, 1).to(dtype=torch.float32),
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )
        h, w = pooled.shape[-2:]
        return pooled.flatten(1).bool(), (h, w)

    def forward(
        self,
        lidar_intensity: torch.Tensor,
        valid_range_mask: torch.Tensor | None = None,
    ) -> HierarchicalLidarOutput:
        x = self._normalize_intensity(lidar_intensity)
        b, t, _, h, w = x.shape
        pixel_valid = self._pixel_mask(x, valid_range_mask)
        x = x * pixel_valid.to(dtype=x.dtype)
        flat = x.reshape(b * t, 1, h, w)
        mask0, grid0_from_mask = self._token_mask(pixel_valid)
        f0, grid0 = self.patch_embed(flat)
        if grid0 != grid0_from_mask:
            raise RuntimeError(
                f"Patch embed grid {grid0} does not match mask grid {grid0_from_mask}"
            )
        f0 = f0 * mask0.unsqueeze(-1).to(dtype=f0.dtype)
        for block in self.stage0:
            f0 = block(f0, mask0, grid0)
        f1, grid1, mask1 = self.merge0(f0, grid0, mask0)
        for block in self.stage1:
            f1 = block(f1, mask1, grid1)
        f2, grid2, mask2 = self.merge1(f1, grid1, mask1)
        for block in self.stage2:
            f2 = block(f2, mask2, grid2)
        return HierarchicalLidarOutput(
            f0_seq=f0.view(b, t, -1, self.embed_dims[0]),
            f1_seq=f1.view(b, t, -1, self.embed_dims[1]),
            f2_seq=f2.view(b, t, -1, self.embed_dims[2]),
            mask0=mask0.view(b, t, -1),
            mask1=mask1.view(b, t, -1),
            mask2=mask2.view(b, t, -1),
            grid0=grid0,
            grid1=grid1,
            grid2=grid2,
        )
