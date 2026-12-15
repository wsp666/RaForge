import pytest
import torch

from raforge.evaluation import (
    SceneEvaluator,
    lidar_local_similarity,
    response_profile_errors,
)


def test_streaming_matches_direct_scene_reduction():
    measured = torch.zeros(3, 96, 96)
    measured[:2, 50, 35] = 1
    measured[0, 53, 60] = 1
    lidar = torch.ones_like(measured)
    predicted = measured.clone()
    predicted[0, 53, 59] = 0.5
    predicted[-1] += 0.2
    errors, counts = response_profile_errors(predicted, measured)
    expected_similarity = (
        lidar_local_similarity(predicted, measured, lidar).double().mean()
    )

    evaluator = SceneEvaluator()
    for part in (slice(0, 1), slice(1, 3)):
        evaluator.update(predicted[part], measured[part], lidar[part, None])
    scores = evaluator.compute()
    assert (scores.frames, scores.peaks) == (3, 3)
    assert scores.d_rp == pytest.approx((errors.sum() / counts.sum()).item())
    assert scores.s_l == pytest.approx(expected_similarity.item())


def test_empty_peaks_and_invalid_batch_do_not_corrupt_scores():
    evaluator = SceneEvaluator()
    grid = torch.zeros(2, 40, 50)
    with pytest.raises(ValueError, match="at least one frame"):
        evaluator.compute()
    evaluator.update(grid, grid, grid + 1)
    before = evaluator.compute()
    assert before.peaks == 0 and before.d_rp is None
    with pytest.raises(ValueError, match="finite"):
        evaluator.update(grid + float("nan"), grid, grid + 1)
    assert evaluator.compute() == before
