"""Radar fidelity metrics for aligned, frame-normalized (batch, range, azimuth) maps."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _check_pair(
    prediction: torch.Tensor, target: torch.Tensor, invalid_rows: int
) -> None:
    if prediction.ndim != 3 or prediction.shape != target.shape:
        raise ValueError("prediction and target must share shape (B, H, W)")
    if not 0 <= invalid_rows < prediction.shape[1]:
        raise ValueError("invalid_rows must lie within the range dimension")
    if not prediction.is_floating_point() or not target.is_floating_point():
        raise ValueError("prediction and target must be floating-point intensity maps")
    if prediction.dtype != target.dtype or prediction.device != target.device:
        raise ValueError("prediction and target must share device and dtype")


def _gaussian_ssim_map(
    prediction: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 7,
    sigma: float = 1.5,
) -> torch.Tensor:
    """Return the local SSIM map for ``(B,H,W)`` normalized images."""
    coords = (
        torch.arange(window_size, device=prediction.device, dtype=prediction.dtype)
        - window_size // 2
    )
    kernel_1d = torch.exp(-(coords.square()) / (2 * sigma**2))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel = (kernel_1d[:, None] * kernel_1d[None, :])[None, None]
    pred = prediction[:, None]
    gt = target[:, None]
    padding = window_size // 2
    mu_pred = F.conv2d(pred, kernel, padding=padding)
    mu_gt = F.conv2d(gt, kernel, padding=padding)
    var_pred = F.conv2d(pred.square(), kernel, padding=padding) - mu_pred.square()
    var_gt = F.conv2d(gt.square(), kernel, padding=padding) - mu_gt.square()
    covariance = F.conv2d(pred * gt, kernel, padding=padding) - mu_pred * mu_gt
    c1 = 0.01**2
    c2 = 0.03**2
    score = ((2 * mu_pred * mu_gt + c1) * (2 * covariance + c2)) / (
        (mu_pred.square() + mu_gt.square() + c1) * (var_pred + var_gt + c2)
    )
    return score[:, 0]


@torch.no_grad()
def lidar_local_similarity(
    prediction: torch.Tensor,
    target: torch.Tensor,
    lidar: torch.Tensor,
    *,
    invalid_rows: int = 6,
    roi_radius: int = 3,
) -> torch.Tensor:
    """Return S_L per frame. LiDAR support comes from the last conditioning frame."""
    _check_pair(prediction, target, invalid_rows)
    if lidar.shape != target.shape or lidar.device != target.device:
        raise ValueError("lidar must share the target shape and device")
    if roi_radius < 0:
        raise ValueError("roi_radius must be non-negative")

    support = lidar[:, None, invalid_rows:] > 0
    roi = F.max_pool2d(support.float(), 2 * roi_radius + 1, 1, roi_radius)[:, 0] > 0
    counts = roi.flatten(1).sum(1)
    if (counts == 0).any():
        raise ValueError("S_L is undefined for a frame without valid LiDAR support")
    scores = _gaussian_ssim_map(prediction[:, invalid_rows:], target[:, invalid_rows:])
    return (scores * roi).flatten(1).sum(1) / counts


@torch.no_grad()
def response_profile_errors(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    invalid_rows: int = 6,
    peak_threshold: float = 0.3,
    peak_nms_window: int = 5,
    alignment_window: int = 5,
    profile_radius: int = 15,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compare normalized range/azimuth response profiles at real-radar peaks.

    Peaks come only from canonical GT and are therefore identical for all
    methods. The prediction center may move within a small alignment window.
    Each profile is normalized by its center response and clipped to [0,1],
    so the distance measures directional decay and sidelobe shape. Returns the
    sum of per-peak errors and the number of eligible peaks for each frame.
    Sum both over a scene, then divide to obtain its response-profile distance.
    Frames with no eligible peaks contribute zero to both sums.
    """
    _check_pair(prediction, target, invalid_rows)
    for name, window in (
        ("peak_nms_window", peak_nms_window),
        ("alignment_window", alignment_window),
    ):
        if window <= 0 or window % 2 == 0:
            raise ValueError(f"{name} must be a positive odd integer")
    if profile_radius <= 0:
        raise ValueError("profile_radius must be positive")

    prediction = prediction[:, invalid_rows:]
    target = target[:, invalid_rows:]
    height, width = target.shape[-2:]
    target_max = F.max_pool2d(
        target[:, None],
        peak_nms_window,
        stride=1,
        padding=peak_nms_window // 2,
    )[:, 0]
    peaks = (target >= peak_threshold) & (target == target_max)
    safe_margin = profile_radius + alignment_window // 2
    peaks[:, :safe_margin] = False
    peaks[:, height - safe_margin :] = False
    peaks[:, :, :safe_margin] = False
    peaks[:, :, width - safe_margin :] = False
    batch_index, target_y, target_x = torch.nonzero(peaks, as_tuple=True)

    error_sum = prediction.new_zeros(prediction.shape[0])
    peak_count = prediction.new_zeros(prediction.shape[0])
    if batch_index.numel() == 0:
        return error_sum, peak_count

    _, pred_indices = F.max_pool2d(
        prediction[:, None],
        alignment_window,
        stride=1,
        padding=alignment_window // 2,
        return_indices=True,
    )
    aligned_flat = pred_indices[batch_index, 0, target_y, target_x]
    pred_y = torch.div(aligned_flat, width, rounding_mode="floor")
    pred_x = aligned_flat.remainder(width)

    offsets = torch.arange(
        -profile_radius,
        profile_radius + 1,
        device=prediction.device,
    )
    target_range = target[
        batch_index[:, None],
        target_y[:, None] + offsets,
        target_x[:, None],
    ]
    target_azimuth = target[
        batch_index[:, None],
        target_y[:, None],
        target_x[:, None] + offsets,
    ]
    pred_range = prediction[
        batch_index[:, None],
        pred_y[:, None] + offsets,
        pred_x[:, None],
    ]
    pred_azimuth = prediction[
        batch_index[:, None],
        pred_y[:, None],
        pred_x[:, None] + offsets,
    ]
    target_scale = target[batch_index, target_y, target_x, None].clamp_min(1e-6)
    pred_scale = prediction[batch_index, pred_y, pred_x, None].clamp_min(1e-6)
    target_range = (target_range / target_scale).clamp(0, 1)
    target_azimuth = (target_azimuth / target_scale).clamp(0, 1)
    pred_range = (pred_range / pred_scale).clamp(0, 1)
    pred_azimuth = (pred_azimuth / pred_scale).clamp(0, 1)
    per_peak_error = 0.5 * (
        (pred_range - target_range).abs().mean(1)
        + (pred_azimuth - target_azimuth).abs().mean(1)
    )
    error_sum.scatter_add_(0, batch_index, per_peak_error)
    peak_count.scatter_add_(0, batch_index, torch.ones_like(per_peak_error))
    return error_sum, peak_count
