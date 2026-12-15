"""Scratch initialization, optimizer scheduling, validation and bundle export."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from raforge import RaForgePipeline
from raforge.cli import main
from raforge.recipes import load_recipe
from raforge.training import train_from_scratch
from raforge.training.checkpoints import inspect_checkpoint
from raforge.training.scratch import _warmup_cosine


@pytest.fixture
def tiny_recipe(make_pipeline):
    config = {
        k: v for k, v in make_pipeline().model.config.items() if not k.startswith("_")
    }
    base = load_recipe("kradar")
    return replace(
        base,
        sensor="test",
        model_config=config,
        training=replace(base.training, early_stop_patience=1),
    )


@pytest.fixture
def pairs():
    lidar = torch.zeros(2, 2, 32, 32)
    lidar[:, :, 13, 12] = 1
    radar = torch.zeros(2, 32, 32)
    radar[:, 13, 11:14] = 1
    return lidar, radar


@pytest.mark.parametrize("sensor", ["kradar", "radelft"])
def test_cosine_schedule(sensor):
    recipe = load_recipe(sensor)
    settings = recipe.training
    duration = settings.warmup_steps + 200
    optimizer = torch.optim.AdamW(
        [torch.nn.Parameter(torch.ones(()))], lr=settings.learning_rate
    )
    scheduler = _warmup_cosine(
        optimizer,
        settings.warmup_steps,
        settings.min_lr / settings.learning_rate,
        duration,
    )
    factor = scheduler.lr_lambdas[0]
    assert scheduler.get_last_lr()[0] == pytest.approx(
        settings.learning_rate / settings.warmup_steps
    )
    assert factor(settings.warmup_steps) == pytest.approx(1.0)
    assert factor(duration) * settings.learning_rate == pytest.approx(settings.min_lr)
    assert factor(duration - 100) == pytest.approx(
        (1 + settings.min_lr / settings.learning_rate) / 2
    )


def test_fresh_model_selection_and_early_stopping(tiny_recipe, pairs, monkeypatch):
    loader = DataLoader(TensorDataset(*pairs), batch_size=2)
    with monkeypatch.context() as patch:
        # Isolate checkpoint selection from the random validation noise.
        scores = iter([0.24, 0.43])
        patch.setattr("raforge.training.scratch._validate", lambda *args: next(scores))
        pipe, history = train_from_scratch(
            tiny_recipe,
            loader,
            validation_loader=loader,
            epochs=5,
            device="cpu",
            seed=7,
        )
    assert [epoch.is_best for epoch in history] == [True, False]
    assert [epoch.validation_loss for epoch in history] == [0.24, 0.43]
    assert [epoch.steps for epoch in history] == [1, 1]
    first_epoch, _ = train_from_scratch(
        tiny_recipe, loader, max_steps=1, device="cpu", seed=7
    )
    selected = pipe.model.state_dict()
    for key, tensor in first_epoch.model.state_dict().items():
        assert torch.equal(selected[key], tensor)
    torch.manual_seed(7)
    initial = tiny_recipe.build_model()
    assert not torch.equal(
        pipe.model.condition_projection.weight, initial.condition_projection.weight
    )


def test_scaler_overflow_before_first_update_cannot_select_initial_weights(
    tiny_recipe, pairs, monkeypatch
):
    class InitialOverflows(torch.amp.GradScaler):
        def __init__(self, *args, **kwargs):
            super().__init__("cpu", init_scale=4.0, enabled=True)
            self.remaining = 2

        def unscale_(self, optimizer):
            if self.remaining:
                # Exercise GradScaler's own overflow detection and skipped step.
                params = optimizer.param_groups[0]["params"]
                next(p.grad for p in params if p.grad is not None).fill_(float("inf"))
                self.remaining -= 1
            return super().unscale_(optimizer)

    snapshots = []
    scores = iter([0.10, 0.20, 0.30, 0.40])

    def validate(model, *args):
        snapshots.append(model.condition_projection.weight.detach().clone())
        return next(scores)

    monkeypatch.setattr(torch.amp, "GradScaler", InitialOverflows)
    monkeypatch.setattr("raforge.training.scratch._validate", validate)
    loader = DataLoader(TensorDataset(*pairs), batch_size=2)
    pipe, history = train_from_scratch(
        tiny_recipe, loader, validation_loader=loader, epochs=5, device="cpu", seed=7
    )
    assert [epoch.steps for epoch in history] == [0, 0, 1, 1]
    assert [epoch.is_best for epoch in history] == [False, False, True, False]
    assert torch.equal(snapshots[0], snapshots[1])
    assert not torch.equal(snapshots[0], snapshots[2])
    assert torch.equal(pipe.model.condition_projection.weight, snapshots[2])


def test_cli_json_recipe_validates_and_saves(tmp_path, tiny_recipe, pairs, capsys):
    lidar, target = pairs
    recipe_path = tmp_path / "training.json"
    recipe_path.write_text(json.dumps(tiny_recipe.to_dict()))
    lidar_path, target_path = tmp_path / "lidar.npy", tmp_path / "radar.npy"
    val_lidar, val_target = tmp_path / "val_lidar.npy", tmp_path / "val_radar.npy"
    np.save(lidar_path, lidar[:1].numpy())
    np.save(target_path, target[:1].numpy())
    np.save(val_lidar, lidar[1:].numpy())
    np.save(val_target, target[1:].numpy())
    output = tmp_path / "my-board"
    inputs = [
        "train",
        "--lidar",
        str(lidar_path),
        "--targets",
        str(target_path),
        "--val-lidar",
        str(val_lidar),
        "--val-targets",
        str(val_target),
        "--output",
        str(output),
        "--device",
        "cpu",
    ]
    main(
        inputs
        + [
            "--recipe",
            str(recipe_path),
            "--output-sensor",
            "my-board",
            "--max-steps",
            "1",
            "--batch-size",
            "1",
            "--num-workers",
            "0",
        ]
    )
    log = capsys.readouterr().out
    assert (
        "val_loss=" in log
        and "minimum validation loss" in log
        and "precision=32-true" in log
    )
    loaded = RaForgePipeline.from_pretrained(tmp_path, sensor="my-board")
    prediction = loaded(lidar[1], seed=7)
    assert prediction.shape == (1, 32, 32)
    assert torch.isfinite(prediction).all()

    checkpoints = tmp_path / "my-board.checkpoints"
    initial = inspect_checkpoint(checkpoints / "last.pt")
    assert initial["progress"]["global_step"] == 1
    recipe_path.unlink()  # The checkpoint carries the custom architecture and recipe.
    main(inputs + ["--resume", "--max-steps", "2"])
    assert "Resuming training" in capsys.readouterr().out
    resumed = inspect_checkpoint(checkpoints / "last.pt")
    assert resumed["run_id"] == initial["run_id"]
    assert resumed["progress"]["global_step"] == 2
    assert resumed["signature"] == initial["signature"]
    selected = torch.load(
        checkpoints / "best.pt", map_location="cpu", weights_only=True
    )["model"]
    reloaded = RaForgePipeline.from_pretrained(output).model
    for name, value in reloaded.state_dict().items():
        assert torch.equal(value, selected[name]), name
