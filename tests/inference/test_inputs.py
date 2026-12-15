"""Input layout and validity masks for single and batched LiDAR windows."""

import numpy as np
import pytest
import torch

from raforge.inference import prepare_inputs


def test_read_only_reversed_window_and_per_frame_mask():
    lidar = np.ones((2, 6, 8), dtype=">f4")[:, :, ::-1]
    lidar.setflags(write=False)
    mask = np.ones_like(lidar, dtype=bool)
    mask[1, -1] = False
    flow = np.zeros((1, 2, 6, 8), dtype=np.float32)
    batch = prepare_inputs(
        lidar,
        window_size=2,
        sample_size=(6, 8),
        invalid_range_rows=2,
        valid_range_mask=mask,
        lidar_flow=flow,
    )
    assert batch.lidar.shape == (1, 2, 6, 8)
    assert batch.lidar_flow.shape == (1, 1, 2, 6, 8)
    assert batch.valid_range_mask.dtype == torch.bool
    assert not batch.lidar[..., :2, :].any()
    assert not batch.valid_range_mask[0, 1, -1].any()
    assert batch.valid_range_mask[0, 0, -1].all()
    assert lidar.min() == 1


def test_batch_masks_align_to_items_and_static_sensor_support():
    lidar = torch.ones(2, 2, 4, 4)
    mask = torch.ones(2, 4, 4, dtype=torch.bool)
    mask[0, 3] = False
    batch = prepare_inputs(
        lidar, window_size=2, sample_size=4, invalid_range_rows=1, valid_range_mask=mask
    )
    assert batch.lidar[0, :, 3].count_nonzero() == 0
    assert batch.lidar[1, :, 3].all()
    assert not batch.valid_range_mask[:, :, 0].any()
    with pytest.raises(ValueError, match="shape"):
        prepare_inputs(lidar, window_size=2, sample_size=4, lidar_flow=lidar)
