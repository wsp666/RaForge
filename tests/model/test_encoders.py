import torch

from raforge.model.encoders import TemporalWindowEncoder
from raforge.model.encoders.fusion import neighbor_frames


def test_rectangular_shifted_windows_support_backpropagation():
    encoder = TemporalWindowEncoder(
        base_channels=8,
        spatial_embed_dims=(8, 16, 24),
        spatial_depths=(2, 2, 1),
        spatial_num_heads=(2, 4, 6),
        ra_motion_mode="no_flow",
    )
    frames = torch.rand(1, 2, 48, 64, requires_grad=True)
    mask = torch.ones_like(frames, dtype=torch.bool)
    mask[..., -16:, :] = False
    dense, fused = encoder(frames, valid_range_mask=mask)
    assert dense.shape == (1, 8, 48, 64)
    assert fused.temporal_tokens.shape == (1, 6 * 8, 16)
    dense.sum().backward()
    assert torch.isfinite(frames.grad).all()
    assert frames.grad.masked_select(~mask).count_nonzero() == 0

    # Check the square-grid path after a differently shaped call on the same module.
    with torch.no_grad():
        square, _ = encoder(frames[..., :32, :32])
        repeated, _ = encoder(frames, valid_range_mask=mask)
    assert square.shape == (1, 8, 32, 32)
    torch.testing.assert_close(repeated, dense.detach())


def test_neighbor_selection_preserves_chronology_across_batch():
    sequence = torch.arange(15).reshape(3, 5, 1)
    reference = torch.tensor([4, 0, 2])
    actual = neighbor_frames(sequence, reference)
    assert actual[..., 0].tolist() == [[0, 1, 2, 3], [6, 7, 8, 9], [10, 11, 13, 14]]
