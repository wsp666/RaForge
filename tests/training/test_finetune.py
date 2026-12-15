"""Real optimizer updates and a reloadable inference bundle, with no datasets."""

import argparse
import math

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from raforge import RaForgePipeline
from raforge.training import PairedSpectra, TrainingConfig, train
from raforge.training.cli import add_finetune_arguments, run_finetune


@pytest.fixture
def pipeline(make_pipeline):
    return make_pipeline()


def test_step_budget_with_external_loader(pipeline, tmp_path):
    lidar = torch.zeros(3, 2, 32, 32)
    lidar[:, :, 10, 12] = 1
    target = lidar[:, -1].clone()
    loader = DataLoader(TensorDataset(lidar, target), batch_size=2)
    before = pipeline.model.condition_projection.weight.detach().clone()
    events = []
    epochs = train(
        pipeline, loader, TrainingConfig(max_steps=3), on_epoch_end=events.append
    )

    assert epochs == events
    assert [(e.epoch, e.steps, e.samples) for e in epochs] == [(1, 2, 3), (2, 1, 2)]
    assert all(math.isfinite(e.mean_loss) for e in epochs)
    assert not pipeline.model.training
    assert not torch.equal(before, pipeline.model.condition_projection.weight)
    prediction = pipeline(lidar[:1], seed=23)
    pipeline.save_pretrained(tmp_path / "trained")
    restored = RaForgePipeline.from_pretrained(tmp_path / "trained")
    torch.testing.assert_close(restored(lidar[:1], seed=23), prediction, atol=0, rtol=0)


def test_empty_loader_restores_model_mode(pipeline):
    with pytest.raises(ValueError, match="no batches"):
        train(pipeline, [], TrainingConfig(epochs=2))
    assert not pipeline.model.training


@pytest.mark.parametrize("output_sensor", [None, "new-board"])
def test_numpy_cli_saves_trained_weights(pipeline, tmp_path, output_sensor):
    weights = tmp_path / "source"
    output = tmp_path / (output_sensor or "tuned")
    pipeline.save_pretrained(weights)
    lidar = np.zeros((1, 2, 32, 32), dtype=np.float32)
    lidar[:, :, 14, 13] = 1
    lidar[..., :4, :] = np.nan  # Sensor-invalid rows are dropped by the adapter.
    lidar_path, target_path = tmp_path / "lidar.npy", tmp_path / "radar.npy"
    np.save(lidar_path, lidar)
    np.save(target_path, lidar[:, -1])
    sample = PairedSpectra(lidar_path, target_path, 2, (32, 32), 4)[0]
    assert all(torch.isfinite(values).all() for values in sample)

    parser = argparse.ArgumentParser()
    add_finetune_arguments(parser)
    args = parser.parse_args(
        [
            "--weights",
            str(weights),
            "--output",
            str(output),
            "--lidar",
            str(lidar_path),
            "--targets",
            str(target_path),
            "--device",
            "cpu",
            "--epochs",
            "1",
        ]
        + (["--output-sensor", output_sensor] if output_sensor else [])
    )
    run_finetune(args)
    trained = (
        RaForgePipeline.from_pretrained(tmp_path, sensor=output_sensor)
        if output_sensor
        else RaForgePipeline.from_pretrained(output)
    )
    assert trained.sensor == (output_sensor or pipeline.sensor)
    assert not torch.equal(
        trained.model.condition_projection.weight,
        pipeline.model.condition_projection.weight,
    )
    with pytest.raises(FileExistsError):
        run_finetune(args)


@pytest.mark.parametrize(
    "kwargs", [{"epochs": 0}, {"max_steps": -1}, {"learning_rate": float("nan")}]
)
def test_rejects_invalid_budget(kwargs):
    with pytest.raises(ValueError):
        TrainingConfig(**kwargs)
