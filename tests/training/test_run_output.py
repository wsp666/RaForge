"""Owned bundle replacement, interrupted publication, and writer exclusion."""

import json
import multiprocessing as mp
from pathlib import Path
from uuid import uuid4

import pytest

from raforge.io import load_bundle
from raforge.training import run_output


@pytest.fixture
def published(tmp_path, make_pipeline):
    out, run_id = tmp_path / "sensor", str(uuid4())
    pipeline = make_pipeline()
    run_output.preflight_output(out, None)
    run_output.publish_output(pipeline, out, run_id)
    return pipeline, out, run_id


@pytest.mark.parametrize("portable_rename", [False, True])
def test_owned_refresh_produces_loadable_bundle(
    published, monkeypatch, portable_rename
):
    import torch

    pipe, out, owner = published
    if portable_rename:
        monkeypatch.setattr(run_output, "_exchange", lambda *args: False)
    with pytest.raises(FileExistsError, match="already exists"):
        run_output.preflight_output(out, None)
    with pytest.raises(FileExistsError, match="owner"):
        run_output.publish_output(pipe, out, str(uuid4()))

    parameter = next(pipe.model.parameters())
    with torch.no_grad():
        parameter.add_(1)
    run_output.publish_output(pipe, out, owner)
    model, config = load_bundle(out)
    assert config.sensor == "test"
    torch.testing.assert_close(next(model.parameters()), parameter)
    assert json.loads((out / ".raforge-training.json").read_text())["run_id"] == owner
    assert not run_output._backup_for(out).exists()


@pytest.mark.parametrize(
    "foreign", ["extra", "symlink", "changed_config", "changed_weights"]
)
def test_preserve_foreign_or_changed_files(published, foreign):
    pipe, out, owner = published
    p = out / "notes.txt"
    if foreign == "extra":
        p.write_text("keep my data")
    elif foreign == "symlink":
        p = out.parent / "external.safetensors"
        (out / "model.safetensors").rename(p)
        try:
            (out / "model.safetensors").symlink_to(p)
        except OSError as exc:
            if getattr(exc, "winerror", None) == 1314:
                pytest.skip("Windows account lacks permission to create symlinks")
            raise
    elif foreign == "changed_config":
        p = out / "config.json"
        p.write_text(p.read_text() + " ")
    else:
        p = out / "model.safetensors"
        with p.open("ab") as stream:
            stream.write(b"changed")
    prior = p.read_bytes()
    with pytest.raises((ValueError, FileExistsError)):
        run_output.publish_output(pipe, out, owner)
    assert p.read_bytes() == prior


def test_fresh_training_refuses_empty_output(tmp_path):
    existing = tmp_path / "sensor"
    existing.mkdir()
    with pytest.raises(FileExistsError):
        run_output.preflight_output(existing, None)


def test_backup_fallback_rolls_back_failed_rename(published, monkeypatch):
    pipe, out, owner = published
    original = (out / "config.json").read_bytes()
    monkeypatch.setattr(run_output, "_exchange", lambda *args: False)
    rename = Path.rename

    def fail_at_publication(self, target):
        if (
            self.parent.name.startswith(".raforge-stage-")
            and self.name == "bundle"
            and target == out
        ):
            raise OSError("simulated second rename failure")
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", fail_at_publication)
    with pytest.raises(OSError, match="second rename"):
        run_output.publish_output(pipe, out, owner)
    run_output.preflight_output(out, owner)
    assert (out / "config.json").read_bytes() == original
    assert not run_output._backup_for(out).exists()


@pytest.mark.parametrize("second_rename_finished", [False, True])
def test_recover_both_interruption_points(published, second_rename_finished):
    import shutil

    _, out, owner = published
    backup = run_output._backup_for(out)
    out.rename(backup)
    if second_rename_finished:
        shutil.copytree(backup, out)
    with pytest.raises(FileExistsError):
        run_output.preflight_output(out, str(uuid4()))
    assert backup.is_dir()
    run_output.preflight_output(out, owner)
    assert not backup.exists()
    assert (out / "model.safetensors").is_file()


def _hold(checkpoint_dir, active, stop):
    with run_output.lock_run(checkpoint_dir):
        active.set()
        stop.wait(15)


def test_writer_lock_released_after_process_termination(tmp_path):
    ctx = mp.get_context("spawn")
    active, stop = ctx.Event(), ctx.Event()
    checkpoint_dir = tmp_path / "training-state"
    worker = ctx.Process(target=_hold, args=(checkpoint_dir, active, stop))
    worker.start()
    try:
        assert active.wait(10), "worker did not acquire the run lock"
        with pytest.raises(BlockingIOError, match="Another process"):
            with run_output.lock_run(checkpoint_dir):
                pytest.fail("a second writer acquired the lock")
    finally:
        worker.terminate()
        worker.join(timeout=10)
    assert not worker.is_alive()
    with run_output.lock_run(checkpoint_dir):
        assert (
            not checkpoint_dir.exists()
        )  # Locking does not create or populate the run directory.


def _report_inherited_descriptor(fd, identity, sender):
    import os

    try:
        info = os.fstat(fd)
        inherited = (info.st_dev, info.st_ino) == identity
    except OSError:
        inherited = False
    sender.send(inherited)
    sender.close()


@pytest.mark.skipif(
    "fork" not in mp.get_all_start_methods(), reason="fork-based DataLoader workers"
)
def test_forked_worker_does_not_keep_rank_zero_lock(tmp_path):
    import os

    ctx = mp.get_context("fork")
    receiver, sender = ctx.Pipe(duplex=False)
    with run_output.lock_run(tmp_path / "state"):
        fd = next(iter(run_output._active_fds))
        info = os.fstat(fd)
        worker = ctx.Process(
            target=_report_inherited_descriptor,
            args=(fd, (info.st_dev, info.st_ino), sender),
        )
        worker.start()
        sender.close()
        try:
            assert receiver.poll(5)
            assert receiver.recv() is False
        finally:
            receiver.close()
            worker.join(timeout=5)
    assert worker.exitcode == 0
