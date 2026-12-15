import pytest
import torch

from raforge.metrics import lidar_local_similarity, response_profile_errors


def test_per_peak_distance_and_small_alignment_offset():
    target = torch.zeros(2, 80, 80)
    target[0, 49, 35] = 1
    prediction = torch.roll(target, 1, dims=-1)
    error, count = response_profile_errors(prediction, target)
    torch.testing.assert_close(error, torch.zeros(2))
    torch.testing.assert_close(count, torch.tensor([1.0, 0.0]))

    prediction[0, 49, 37] = 0.5
    error, _ = response_profile_errors(prediction, target)
    assert error[0].item() == pytest.approx(0.5 / (2 * 31))


def test_local_similarity_uses_occupied_regions_and_valid_range():
    lidar = torch.zeros(1, 80, 80)
    lidar[0, 43, 36] = 1
    target = lidar.clone()
    prediction = target.clone()
    prediction[:, :6] = 1
    prediction[:, 70, 70] = 1
    torch.testing.assert_close(
        lidar_local_similarity(prediction, target, lidar), torch.ones(1)
    )
    prediction[:, 43, 36] = 0
    assert lidar_local_similarity(prediction, target, lidar).item() < 1
    with pytest.raises(ValueError, match="without valid LiDAR support"):
        lidar_local_similarity(prediction, target, lidar * 0)
