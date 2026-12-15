"""Atomic, self-contained checkpoints for resuming a RaForge training run."""

from __future__ import annotations

import os
import random
import shutil
import tempfile
from collections import OrderedDict
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import numpy as np
import torch
import torch.distributed as dist
from torch import nn

from .distributed import DistributedContext

_FORMAT = "raforge.scratch"
_VERSION = 1


def new_run_id(context: DistributedContext) -> str:
    """Generate one identifier for all checkpoints and exports from this run."""
    identifier = [str(uuid4()) if context.is_main else None]
    if context.distributed:
        dist.broadcast_object_list(identifier, src=0)
    return identifier[0]


def _generators(train_loader, validation_loader):
    """Discover private PyTorch RNG streams used for shuffling and worker seeds."""
    result = {}
    for role, loader in (("train", train_loader), ("validation", validation_loader)):
        if loader is None:
            continue
        batch_sampler = getattr(loader, "batch_sampler", None)
        for name, owner in (
            ("loader", loader),
            ("sampler", getattr(loader, "sampler", None)),
            ("batch_sampler", batch_sampler),
            ("batch_sampler.sampler", getattr(batch_sampler, "sampler", None)),
        ):
            generator = getattr(owner, "generator", None)
            if isinstance(generator, torch.Generator):
                result[f"{role}.{name}"] = generator
    return result


def _loader_rng(train_loader, validation_loader):
    streams = {}
    aliases = {}
    owners = {}
    for key, generator in _generators(train_loader, validation_loader).items():
        original = owners.setdefault(id(generator), key)
        aliases[key] = original
        if key == original:
            streams[key] = generator.get_state()
    return {"streams": streams, "aliases": aliases}


def capture_rng(device, train_loader, validation_loader=None) -> dict[str, Any]:
    """Snapshot this rank's process RNGs and explicit train/validation loader generators."""
    device = torch.device(device)
    algorithm, keys, position, has_gauss, cached_gaussian = np.random.get_state()
    return {
        "python": random.getstate(),
        # NumPy arrays require unsafe globals during pickle loading. Save the
        # small MT19937 key vector as plain integers for weights_only=True.
        "numpy": (algorithm, keys.tolist(), position, has_gauss, cached_gaussian),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "loaders": _loader_rng(train_loader, validation_loader),
    }


def restore_rng(
    state: dict[str, Any], device, train_loader, validation_loader=None
) -> None:
    """Restore a rank-local snapshot onto the same loader generator topology."""
    device = torch.device(device)
    if (state["cuda"] is not None) != (device.type == "cuda"):
        raise ValueError(
            "The checkpoint RNG device type differs from the training device"
        )
    generators = _generators(train_loader, validation_loader)
    saved = state["loaders"]
    aliases = {}
    owners = {}
    for name, generator in generators.items():
        aliases[name] = owners.setdefault(id(generator), name)
    if aliases != saved["aliases"] or set(aliases.values()) != set(saved["streams"]):
        raise ValueError(
            "The DataLoader/sampler generator layout differs from the checkpoint"
        )
    for name, generator_state in saved["streams"].items():
        generators[name].set_state(generator_state)
    random.setstate(state["python"])
    algorithm, keys, position, has_gauss, cached_gaussian = state["numpy"]
    np.random.set_state(
        (
            algorithm,
            np.asarray(keys, dtype=np.uint32),
            position,
            has_gauss,
            cached_gaussian,
        )
    )
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)


def _on_cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, OrderedDict):
        result = OrderedDict((k, _on_cpu(v)) for k, v in value.items())
        if hasattr(value, "_metadata"):
            result._metadata = value._metadata
        return result
    if isinstance(value, Mapping):
        return {k: _on_cpu(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_on_cpu(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_on_cpu(v) for v in value)
    if value is None or type(value) in (int, float, str, bool, bytes):
        return value
    raise TypeError(f"Unsupported training checkpoint value: {type(value).__name__}")


def _publish(directory: Path, payload: dict, is_best: bool) -> None:
    """Stage complete files on the same filesystem, then atomically replace each name."""
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".checkpoint-", dir=directory) as temp:
        staging = Path(temp)
        primary = staging / "snapshot"
        with primary.open("wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        if is_best:
            best = staging / "best.pt"
            try:
                os.link(primary, best)
            except OSError:
                shutil.copyfile(primary, best)
            os.replace(best, directory / "best.pt")
        # last.pt is the authoritative resume cursor. Publish it last.
        os.replace(primary, directory / "last.pt")


def save_checkpoint(
    directory: str | Path,
    *,
    context: DistributedContext,
    model: nn.Module,
    optimizer,
    scheduler,
    scaler,
    run_id: str,
    signature: dict,
    progress: dict,
    best_model: dict | None,
    rng: dict,
    epoch_start_rng: dict | None,
    rank_progress: dict | None = None,
    is_best: bool = False,
) -> None:
    """Save rank-zero model state and every rank's independent sampling/replay state.

    All ranks call this function at the same boundary. Both best.pt and last.pt
    carry the full state needed to resume independently.
    """
    local = {
        "rng": rng,
        "epoch_start_rng": epoch_start_rng,
        "rank_progress": rank_progress,
    }
    if context.distributed:
        rank_states = [None] * context.world_size if context.is_main else None
        dist.gather_object(local, rank_states, dst=0)
    else:
        rank_states = [local]

    def write():
        UUID(run_id)
        current = _on_cpu(model.state_dict())
        # Record the model selected at this point even if its sibling best.pt
        # is later moved, removed, or belongs to another branch of the run.
        best = current if is_best else _on_cpu(best_model)
        payload = {
            "format": _FORMAT,
            "format_version": _VERSION,
            "run_id": run_id,
            "world_size": context.world_size,
            "signature": _on_cpu(signature),
            "progress": _on_cpu(progress),
            "model": current,
            "best_model": best,
            "optimizer": _on_cpu(optimizer.state_dict()),
            "scheduler": _on_cpu(scheduler.state_dict()),
            "scaler": _on_cpu(scaler.state_dict()) if scaler is not None else None,
            "rank_states": _on_cpu(rank_states),
        }
        _publish(Path(directory), payload, is_best)

    context.run_on_main(write)


def _read(path: str | Path) -> dict:
    source = Path(path)
    state = torch.load(source, map_location="cpu", mmap=True, weights_only=True)
    if (
        not isinstance(state, dict)
        or state.get("format") != _FORMAT
        or state.get("format_version") != _VERSION
    ):
        raise ValueError(
            f"Expected a version {_VERSION} RaForge training checkpoint in {source}"
        )
    required = {
        "run_id",
        "world_size",
        "signature",
        "progress",
        "model",
        "optimizer",
        "scheduler",
        "scaler",
        "best_model",
        "rank_states",
    }
    if missing := required - state.keys():
        raise ValueError(
            f"Incomplete RaForge checkpoint, missing {', '.join(sorted(missing))}"
        )
    try:
        UUID(state["run_id"])
    except (TypeError, ValueError, AttributeError) as error:
        raise ValueError("Invalid checkpoint run_id") from error
    if (
        not isinstance(state["rank_states"], list)
        or len(state["rank_states"]) != state["world_size"]
    ):
        raise ValueError("Invalid number of rank-local checkpoint states")
    return state


def inspect_checkpoint(path: str | Path) -> dict:
    """Read run identity, resume signature and progress without paging weights into RAM."""
    state = _read(path)
    return {
        name: state[name] for name in ("run_id", "world_size", "signature", "progress")
    }


def load_checkpoint(
    path: str | Path,
    *,
    context: DistributedContext,
    model: nn.Module,
    optimizer,
    scheduler,
    scaler,
    signature: dict,
) -> dict:
    """Restore strict state on each rank, leaving RNG replay timing to the training loop."""

    def read():
        state = _read(path)
        if state["world_size"] != context.world_size:
            raise ValueError(
                f"Checkpoint world_size={state['world_size']} differs from current world_size={context.world_size}"
            )
        saved = state["signature"]
        if saved != signature:
            differences = [
                key
                for key in sorted(saved.keys() | signature.keys())
                if key not in saved
                or key not in signature
                or saved[key] != signature[key]
            ]
            raise ValueError(
                f"Training checkpoint signature mismatch: {', '.join(differences)}"
            )
        rank_state = state["rank_states"][context.rank]
        if (
            not isinstance(rank_state, dict)
            or not {"rng", "epoch_start_rng", "rank_progress"} <= rank_state.keys()
        ):
            raise ValueError("Invalid rank-local checkpoint state")
        if (scaler is None) != (state["scaler"] is None):
            raise ValueError(
                "Gradient scaler configuration differs from the checkpoint"
            )
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if scaler is not None:
            scaler.load_state_dict(state["scaler"])
        return {
            **rank_state,
            "run_id": state["run_id"],
            "world_size": state["world_size"],
            "signature": saved,
            "progress": state["progress"],
            "best_model": state["best_model"],
        }

    if not context.distributed:
        return read()
    result = None
    error = None
    try:
        result = read()
    except Exception as exc:
        error = f"rank {context.rank}: {type(exc).__name__}: {exc}"
    errors = [None] * context.world_size
    dist.all_gather_object(errors, error)
    failed = [message for message in errors if message]
    if failed:
        raise RuntimeError("Training checkpoint restore failed: " + " | ".join(failed))
    return result
