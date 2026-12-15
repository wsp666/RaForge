import random

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from raforge.training.checkpoints import (
    capture_rng,
    inspect_checkpoint,
    load_checkpoint,
    new_run_id,
    restore_rng,
    save_checkpoint,
)
from raforge.training.distributed import DistributedContext


def make_training_state():
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.8)
    scaler = torch.amp.GradScaler("cpu", init_scale=128.0, growth_interval=1)
    return dict(model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler)


def train_step(state):
    value = state["model"](torch.ones(2, 3)).square().mean()
    state["scaler"].scale(value).backward()
    state["scaler"].step(state["optimizer"])
    state["scaler"].update()
    state["optimizer"].zero_grad()
    state["scheduler"].step()


def draws(loader, validation):
    return (
        random.random(),
        np.random.normal(),
        torch.randn(5),
        torch.cat([row for (row,) in loader]),
        torch.cat([row for (row,) in validation]),
    )


def test_restore_last_keeps_historical_best_and_all_optimizer_state(tmp_path):
    context = DistributedContext(0, 1, torch.device("cpu"))
    state = make_training_state()
    train_step(state)
    data = TensorDataset(torch.arange(12))
    loader = DataLoader(
        data, batch_size=3, shuffle=True, generator=torch.Generator().manual_seed(3)
    )
    validation = DataLoader(
        data, batch_size=4, shuffle=True, generator=torch.Generator().manual_seed(5)
    )
    rng = capture_rng("cpu", loader, validation)
    best = {k: v.clone() for k, v in state["model"].state_dict().items()}
    common = dict(
        context=context,
        run_id=new_run_id(context),
        signature={"schedule": 20},
        epoch_start_rng=rng,
    )
    save_checkpoint(
        tmp_path,
        **state,
        **common,
        rng=rng,
        progress={"epoch": 0},
        best_model=best,
        is_best=True,
    )
    train_step(state)
    draws(loader, validation)
    resumed_rng = capture_rng("cpu", loader, validation)
    expected_draws = draws(loader, validation)
    save_checkpoint(
        tmp_path,
        **state,
        **common,
        rng=resumed_rng,
        progress={"epoch": 1, "stale": 1},
        best_model=best,
        rank_progress={"samples": 4},
    )
    metadata = inspect_checkpoint(tmp_path / "last.pt")
    assert metadata == {
        "run_id": common["run_id"],
        "signature": common["signature"],
        "progress": {"epoch": 1, "stale": 1},
        "world_size": 1,
    }
    assert inspect_checkpoint(tmp_path / "best.pt")["progress"]["epoch"] == 0
    (tmp_path / "best.pt").unlink()

    fresh = make_training_state()
    saved = load_checkpoint(
        tmp_path / "last.pt", **fresh, context=context, signature=common["signature"]
    )
    assert saved["rank_progress"] == {"samples": 4}
    for name, tensor in state["model"].state_dict().items():
        torch.testing.assert_close(fresh["model"].state_dict()[name], tensor)
        torch.testing.assert_close(saved["best_model"][name], best[name])
        assert not torch.equal(best[name], tensor)
    for key in ("exp_avg", "exp_avg_sq", "step"):
        a = state["optimizer"].state_dict()["state"][0][key]
        b = fresh["optimizer"].state_dict()["state"][0][key]
        torch.testing.assert_close(a, b)
    assert state["scheduler"].state_dict() == fresh["scheduler"].state_dict()
    assert state["scaler"].state_dict() == fresh["scaler"].state_dict()
    restore_rng(saved["rng"], "cpu", loader, validation)
    for actual, expected in zip(draws(loader, validation), expected_draws):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    # Continue on both sides to check parameter groups and moments together.
    train_step(fresh)
    train_step(state)
    for a, b in zip(state["model"].parameters(), fresh["model"].parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_failed_write_leaves_completed_checkpoint_intact(tmp_path, monkeypatch):
    context = DistributedContext(0, 1, torch.device("cpu"))
    kwargs = dict(
        **make_training_state(),
        context=context,
        signature={"sensor": "test"},
        run_id=new_run_id(context),
        progress={"epoch": 3},
        rng=capture_rng("cpu", []),
        epoch_start_rng=None,
        best_model=None,
    )
    save_checkpoint(tmp_path, **kwargs)
    old = (tmp_path / "last.pt").read_bytes()

    def fail(_value, stream):
        stream.write(b"incomplete")
        raise OSError("injected write failure")

    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(OSError, match="injected"):
        save_checkpoint(tmp_path, **kwargs, is_best=True)
    assert (tmp_path / "last.pt").read_bytes() == old
    assert not (tmp_path / "best.pt").exists()


def test_resume_rejects_mismatched_signature_and_loader_generators(tmp_path):
    context = DistributedContext(0, 1, torch.device("cpu"))
    state = make_training_state()
    data = TensorDataset(torch.arange(6))
    generator = torch.Generator()
    loader = DataLoader(data, shuffle=True, generator=generator)
    rng = capture_rng("cpu", loader)
    args = dict(
        **state,
        context=context,
        signature={"sensor": "test"},
        run_id=new_run_id(context),
        progress={},
        rng=rng,
        epoch_start_rng=rng,
        best_model=None,
    )
    save_checkpoint(tmp_path, **args)
    with pytest.raises(ValueError, match="signature mismatch: sensor"):
        load_checkpoint(
            tmp_path / "last.pt",
            **state,
            context=context,
            signature={"sensor": "other"},
        )
    # Two streams with identical seeds are distinct from one shared stream.
    loader.sampler.generator = torch.Generator()
    with pytest.raises(ValueError, match="generator layout"):
        restore_rng(rng, "cpu", loader)
