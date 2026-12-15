"""Replay genuine training updates from native mid-epoch and end-of-epoch snapshots."""

from dataclasses import replace

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from raforge.recipes import load_recipe
from raforge.training import checkpoints, train_from_scratch
from raforge.training.run_output import lock_run


@pytest.fixture
def recipe(make_pipeline):
    model = {
        k: v for k, v in make_pipeline().model.config.items() if not k.startswith("_")
    }
    base = load_recipe("kradar")
    return replace(
        base,
        sensor="test",
        model_config=model,
        training=replace(base.training, warmup_steps=1, early_stop_patience=20),
    )


def make_loader(*, shuffle, external_rng=False, workers=0, batch_size=2):
    windows = torch.zeros(5, 2, 32, 32)
    targets = torch.zeros(5, 32, 32)
    for i in range(5):
        windows[i, :, 9 + i, 10 + i] = 1
        targets[i, 9 + i, 9 + i : 12 + i] = 1
    generator = torch.Generator().manual_seed(123) if external_rng else None
    return DataLoader(
        TensorDataset(windows, targets),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=workers,
    )


def assert_identical(a, b):
    if isinstance(a, torch.Tensor):
        assert a.dtype == b.dtype and torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_identical(a[key], b[key])
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for first, second in zip(a, b):
            assert_identical(first, second)
    else:
        assert a == b


@pytest.mark.parametrize("external_rng,workers", [(False, 0), (True, 1)])
def test_replay_shuffled_partial_epoch(
    tmp_path, recipe, monkeypatch, external_rng, workers
):
    def run(directory, resume=None):
        return train_from_scratch(
            recipe,
            make_loader(shuffle=True, external_rng=external_rng, workers=workers),
            validation_loader=make_loader(shuffle=False, external_rng=external_rng),
            epochs=3,
            seed=71,
            device="cpu",
            checkpoint_dir=directory,
            resume_from=resume,
            save_every_steps=2,
        )

    reference, reference_history = run(tmp_path / "reference")
    interrupted = tmp_path / "interrupted"
    save = checkpoints.save_checkpoint

    def interrupt(directory, **kw):
        save(directory, **kw)
        if kw["progress"]["global_step"] == 4:
            raise InterruptedError("test interruption")

    with monkeypatch.context() as patch:
        patch.setattr(checkpoints, "save_checkpoint", interrupt)
        with pytest.raises(InterruptedError):
            run(interrupted)
    partial = checkpoints.inspect_checkpoint(interrupted / "last.pt")["progress"]
    assert (partial["epoch"], partial["next_batch"], partial["global_step"]) == (
        2,
        1,
        4,
    )
    restored, history = run(interrupted, resume=interrupted / "last.pt")

    assert history == reference_history
    assert_identical(reference.model.state_dict(), restored.model.state_dict())
    control = torch.load(
        tmp_path / "reference" / "last.pt", map_location="cpu", weights_only=True
    )
    resumed = torch.load(interrupted / "last.pt", map_location="cpu", weights_only=True)
    for key in (
        "model",
        "optimizer",
        "scheduler",
        "scaler",
        "progress",
        "rank_states",
        "best_model",
    ):
        assert_identical(resumed[key], control[key])


def test_extend_completed_half_epoch_and_keep_lr_schedule(tmp_path, recipe):
    def run(steps, resume=None):
        return train_from_scratch(
            recipe,
            make_loader(shuffle=True),
            epochs=2,
            max_steps=steps,
            seed=8,
            device="cpu",
            checkpoint_dir=tmp_path,
            resume_from=resume,
        )

    _, first = run(2)
    path = tmp_path / "last.pt"
    before = checkpoints.inspect_checkpoint(path)
    assert before["progress"]["next_batch"] == 2
    assert not (tmp_path / "best.pt").exists()
    _, extended = run(4, resume=path)
    after = checkpoints.inspect_checkpoint(path)
    assert after["run_id"] == before["run_id"]
    assert (
        after["progress"]["schedule_steps"] == before["progress"]["schedule_steps"] == 2
    )
    assert after["progress"]["global_step"] == 4
    assert extended[:1] == first
    assert [(row.epoch, row.steps, row.samples) for row in extended] == [
        (1, 2, 4),
        (1, 1, 1),
        (2, 1, 2),
    ]
    assert extended[-1].learning_rate == pytest.approx(recipe.training.min_lr)
    with pytest.raises(ValueError, match="train_loader"):
        train_from_scratch(
            recipe,
            make_loader(shuffle=True, batch_size=1),
            resume_from=path,
            max_steps=5,
            device="cpu",
        )


def test_resume_finished_best_checkpoint_without_extra_update(tmp_path, recipe):
    train = make_loader(shuffle=True)
    val = make_loader(shuffle=False)
    trained, history = train_from_scratch(
        recipe,
        train,
        validation_loader=val,
        checkpoint_dir=tmp_path,
        epochs=1,
        device="cpu",
    )
    branch = tmp_path / "branch"
    restored, replayed = train_from_scratch(
        recipe,
        make_loader(shuffle=True),
        validation_loader=make_loader(shuffle=False),
        resume_from=tmp_path / "best.pt",
        checkpoint_dir=branch,
        device="cpu",
    )
    assert replayed == history
    assert_identical(trained.model.state_dict(), restored.model.state_dict())
    source = torch.load(tmp_path / "best.pt", map_location="cpu", weights_only=True)
    copy = torch.load(branch / "last.pt", map_location="cpu", weights_only=True)
    assert_identical(source, copy)


def test_python_training_cannot_claim_another_run(tmp_path, recipe):
    directory = tmp_path / "checkpoints"
    loader = make_loader(shuffle=False)
    train_from_scratch(
        recipe, loader, checkpoint_dir=directory, max_steps=1, device="cpu"
    )
    last = directory / "last.pt"
    source = checkpoints.inspect_checkpoint(last)
    with pytest.raises(FileExistsError, match="another training run"):
        train_from_scratch(
            recipe, loader, checkpoint_dir=directory, max_steps=1, device="cpu"
        )
    with lock_run(directory), pytest.raises(BlockingIOError, match="Another process"):
        train_from_scratch(
            recipe,
            loader,
            checkpoint_dir=directory,
            resume_from=last,
            max_steps=2,
            device="cpu",
        )
    assert checkpoints.inspect_checkpoint(last) == source
