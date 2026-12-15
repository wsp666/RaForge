"""Train a newly initialized sensor model using a standalone RaForge recipe."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Callable, Iterable, Iterator, Sequence, Sized
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from ..inference import RaForgePipeline
from ..model import RaForgeModel
from ..recipes import TrainingRecipe, load_recipe
from . import checkpoints
from .data import PairedSpectra, prepare_training_batch
from .distributed import DistributedContext
from .engine import EpochResult
from .run_output import lock_run

Batches = Iterable[Sequence[torch.Tensor]]


@dataclass(frozen=True)
class ScratchEpochResult(EpochResult):
    """Epoch totals, the last applied LR and whether validation improved so far."""

    validation_loss: float | None
    learning_rate: float
    is_best: bool


def resolve_precision(
    requested: str | None, recipe_precision: str, device: torch.device
) -> str:
    """Resolve the recipe precision on this device, including FP32 CPU runs."""
    mode = requested or recipe_precision
    if mode == "16-mixed" and device.type != "cuda":
        if requested is not None:
            raise ValueError("Explicit 16-mixed precision requires a CUDA device")
        return "32-true"
    if mode not in {"16-mixed", "bf16-mixed", "32-true"}:
        raise ValueError(f"Unsupported training precision: {mode}")
    if (
        mode == "bf16-mixed"
        and device.type == "cuda"
        and not torch.cuda.is_bf16_supported()
    ):
        raise ValueError("This CUDA device does not support bf16-mixed training")
    return mode


def _autocast(precision: str, device: torch.device):
    if precision == "32-true":
        return nullcontext()
    dtype = torch.float16 if precision == "16-mixed" else torch.bfloat16
    return torch.autocast(device_type=device.type, dtype=dtype)


def _warmup_cosine(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    min_lr_ratio: float,
    total_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Reproduce the per-optimizer-step LR multiplier used in the training archive."""

    def multiplier(step: int) -> float:
        if step < warmup_steps:
            return max(1e-8, (step + 1) / warmup_steps)
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        cosine = 0.5 * (1 + math.cos(math.pi * progress))
        return min_lr_ratio + (1 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def _schedule_steps(loader: Batches, epochs: int, max_steps: int | None) -> int:
    try:
        steps = len(loader) if isinstance(loader, Sized) else None
    except TypeError:  # DataLoader(IterableDataset) may have no defined length.
        steps = None
    if steps is None:
        if max_steps is None:
            raise ValueError("Provide max_steps for a loader without a known length")
        return max_steps
    if steps < 1:
        raise ValueError("The training loader is empty")
    total = epochs * steps
    return min(total, max_steps) if max_steps is not None else total


@torch.no_grad()
def _validate(
    model: RaForgeModel, loader: Batches, context: DistributedContext, precision: str
) -> float:
    model.eval()
    loss_sum, samples = 0.0, 0
    for lidar, target in loader:
        lidar, target, valid = prepare_training_batch(model, lidar, target)
        with _autocast(precision, context.device):
            loss, _ = model(lidar, None, target, valid_range_mask=valid)
        loss_sum += loss.item() * len(target)
        samples += len(target)
    loss_sum, samples = context.reduce_metrics(loss_sum, samples)
    if not samples:
        raise ValueError("The validation loader is empty")
    mean_loss = loss_sum / samples
    if not math.isfinite(mean_loss):
        raise FloatingPointError("Non-finite validation loss")
    return mean_loss


@dataclass
class _Cursor:
    """Position of the next batch, plus run-wide validation decisions."""

    epoch: int = 1
    next_batch: int = 0
    global_step: int = 0
    best_loss: float | None = None
    stale_epochs: int = 0
    stopped_early: bool = False
    history: list[ScratchEpochResult] = field(default_factory=list)

    @classmethod
    def from_progress(cls, data: dict) -> _Cursor:
        return cls(
            epoch=data["epoch"],
            next_batch=data["next_batch"],
            global_step=data["global_step"],
            best_loss=data["best_loss"],
            stale_epochs=data["stale_epochs"],
            stopped_early=data["stopped_early"],
            history=[ScratchEpochResult(**row) for row in data["history"]],
        )


@dataclass
class _PartialEpoch:
    """Contributions on this rank since the last validation/report boundary."""

    loss_sum: float = 0.0
    samples: int = 0
    updates: int = 0
    learning_rate: float = 0.0


def _known_length(value) -> int | None:
    try:
        return len(value) if isinstance(value, Sized) else None
    except TypeError:
        return None


def _loader_signature(loader: Batches | None) -> dict | None:
    if loader is None:
        return None
    if isinstance(loader, Iterator):
        raise ValueError(
            "Resumable training needs a re-iterable loader to replay a batch cursor"
        )
    if (
        getattr(loader, "persistent_workers", False)
        or getattr(loader, "in_order", True) is False
    ):
        raise ValueError(
            "Resumable loaders require ordered batches and persistent_workers=False to replay worker seeds"
        )
    dataset = getattr(loader, "dataset", None)
    sampler = getattr(loader, "sampler", None)

    def typename(value):
        return f"{type(value).__module__}.{type(value).__qualname__}"

    identity = {
        "type": typename(loader),
        "batches": _known_length(loader),
        "dataset": typename(dataset),
        "samples": _known_length(dataset),
        "batch_size": getattr(loader, "batch_size", None),
        "num_workers": getattr(loader, "num_workers", None),
        "drop_last": getattr(loader, "drop_last", None),
        "sampler": typename(sampler),
        "batch_sampler": typename(getattr(loader, "batch_sampler", None)),
        "sampler_options": {
            k: getattr(sampler, k)
            for k in (
                "shuffle",
                "replacement",
                "seed",
                "num_replicas",
                "drop_last",
                "num_samples",
            )
            if hasattr(sampler, k)
        },
    }
    if isinstance(dataset, PairedSpectra):
        arrays = []
        for array in (dataset.lidar, dataset.targets):
            digest = hashlib.sha256()
            for index in sorted({0, len(array) // 2, len(array) - 1}):
                digest.update(np.ascontiguousarray(array[index]).tobytes())
            arrays.append(
                {
                    "shape": list(array.shape),
                    "dtype": str(array.dtype),
                    "sample_sha256": digest.hexdigest(),
                }
            )
        identity["arrays"] = arrays
    elif isinstance(dataset, torch.utils.data.TensorDataset):
        identity["tensors"] = [
            {"shape": list(t.shape), "dtype": str(t.dtype)} for t in dataset.tensors
        ]
    return identity


@contextmanager
def _checkpoint_writer(
    context: DistributedContext,
    directory: str | Path | None,
    resume_from: str | Path | None,
):
    """Hold the rank-zero writer lock and check ownership before model updates."""
    if directory is None and resume_from is None:
        yield {}
        return
    metadata = [{}]
    with ExitStack() as held:

        def open_run() -> None:
            if directory is not None:
                held.enter_context(lock_run(directory))
            if resume_from is not None:
                metadata[0] = checkpoints.inspect_checkpoint(resume_from)
            if directory is not None:
                for name in ("last.pt", "best.pt"):
                    existing = Path(directory) / name
                    if existing.exists() and (
                        resume_from is None
                        or checkpoints.inspect_checkpoint(existing)["run_id"]
                        != metadata[0]["run_id"]
                    ):
                        raise FileExistsError(
                            f"Checkpoint belongs to another training run: {existing}"
                        )

        context.run_on_main(open_run)
        if context.distributed:
            torch.distributed.broadcast_object_list(metadata, src=0)
        yield metadata[0]


def train_from_scratch(
    recipe: TrainingRecipe | str | Path,
    loader: Batches,
    *,
    validation_loader: Batches | None = None,
    device: str | torch.device = "auto",
    epochs: int | None = None,
    max_steps: int | None = None,
    precision: str | None = None,
    seed: int | None = None,
    output_sensor: str | None = None,
    distributed: DistributedContext | None = None,
    checkpoint_dir: str | Path | None = None,
    resume_from: str | Path | None = None,
    save_every_steps: int | None = None,
    on_epoch_end: Callable[[ScratchEpochResult], None] | None = None,
) -> tuple[RaForgePipeline, list[ScratchEpochResult]]:
    """Initialize fresh model parameters and train on caller-provided paired batches.

    Each loader yields (lidar, target), shaped (B,T,H,W) and (B,H,W). The
    callable builds the model after seeding. With validation it restores the
    epoch with the lowest sample-weighted validation loss. Otherwise it returns
    the final model. The caller can save either via pipeline.save_pretrained().

    With checkpoint_dir, each completed epoch writes last.pt and validation
    improvements also write best.pt. save_every_steps additionally refreshes
    last.pt during an epoch. resume_from reloads the training state and loader
    position. Increasing the total budget continues the saved LR schedule.
    Extending a completed partial epoch retains its earlier validation as a
    separate history row. Custom loaders must replay their epoch ordering
    and transformations from the saved RNG state.

    Under torchrun, shard the training loader so every rank takes the same
    number of steps, and assign each validation example to exactly one rank.
    Pass the active DistributedContext when creating your own samplers.
    """
    execution = (
        nullcontext(distributed)
        if distributed is not None
        else DistributedContext.from_environment(device)
    )
    with (
        execution as context,
        _checkpoint_writer(context, checkpoint_dir, resume_from) as metadata,
    ):
        return _train_from_scratch_locked(
            recipe,
            loader,
            context=context,
            metadata=metadata,
            validation_loader=validation_loader,
            epochs=epochs,
            max_steps=max_steps,
            precision=precision,
            seed=seed,
            output_sensor=output_sensor,
            checkpoint_dir=checkpoint_dir,
            resume_from=resume_from,
            save_every_steps=save_every_steps,
            on_epoch_end=on_epoch_end,
        )


def _train_from_scratch_locked(
    recipe: TrainingRecipe | str | Path,
    loader: Batches,
    *,
    validation_loader: Batches | None = None,
    epochs: int | None = None,
    max_steps: int | None = None,
    precision: str | None = None,
    seed: int | None = None,
    output_sensor: str | None = None,
    context: DistributedContext,
    metadata: dict,
    checkpoint_dir: str | Path | None = None,
    resume_from: str | Path | None = None,
    save_every_steps: int | None = None,
    on_epoch_end: Callable[[ScratchEpochResult], None] | None = None,
) -> tuple[RaForgePipeline, list[ScratchEpochResult]]:
    if not isinstance(recipe, TrainingRecipe):
        recipe = load_recipe(recipe)
    settings = recipe.training
    tracking = checkpoint_dir is not None or resume_from is not None
    if save_every_steps is not None and (
        type(save_every_steps) is not int
        or save_every_steps < 1
        or checkpoint_dir is None
    ):
        raise ValueError(
            "save_every_steps requires a positive integer and checkpoint_dir"
        )
    previous = metadata.get("progress", {})
    saved_signature = metadata.get("signature", {})
    if epochs is None:
        epochs = previous.get("epochs", settings.max_epochs)
    if max_steps is None:
        max_steps = previous.get("max_steps")
    if seed is None:
        seed = saved_signature.get("seed", settings.seed)
    if precision is None:
        precision = saved_signature.get("precision")
    if output_sensor is None:
        output_sensor = saved_signature.get("sensor", recipe.sensor)
    if (
        type(epochs) is not int
        or epochs < 1
        or (max_steps is not None and (type(max_steps) is not int or max_steps < 1))
    ):
        raise ValueError("epochs and max_steps must be positive integers")
    total_steps = _schedule_steps(loader, epochs, max_steps)
    if previous:
        completed_epochs = previous["epoch"] - (previous["next_batch"] == 0)
        if epochs < completed_epochs or (
            max_steps is not None and max_steps < previous["global_step"]
        ):
            raise ValueError(
                "Resume budgets cannot be below the completed epochs or optimizer updates"
            )
        total_steps = previous["schedule_steps"]
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer between 0 and 2**32 - 1")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    mode = resolve_precision(precision, settings.precision, context.device)
    model = recipe.build_model()
    if model.config.ra_motion_mode != "no_flow":
        raise ValueError("Paired occupancy-only training requires a no_flow model")
    pipe = RaForgePipeline(model, sensor=output_sensor).to(context.device)
    network = context.wrap(
        model, find_unused_parameters=settings.find_unused_parameters
    )
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=settings.learning_rate,
        weight_decay=settings.weight_decay,
        betas=tuple(settings.betas),
        eps=settings.eps,
    )
    scheduler = _warmup_cosine(
        optimizer,
        settings.warmup_steps,
        settings.min_lr / settings.learning_rate,
        total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=mode == "16-mixed")
    state = _Cursor()
    partial = _PartialEpoch(learning_rate=optimizer.param_groups[0]["lr"])
    best_state = None
    resume_rng = epoch_start_rng = None
    signature = {}
    run_id = None
    if tracking:
        local_loaders = (
            _loader_signature(loader),
            _loader_signature(validation_loader),
        )
        rank_loaders = [local_loaders]
        if context.distributed:
            # Validation shards can have different lengths. Keep their
            # identities rank-specific while using one shared run manifest.
            rank_loaders = [None] * context.world_size
            torch.distributed.all_gather_object(rank_loaders, local_loaders)
        signature = {
            "recipe": json.loads(json.dumps(recipe.to_dict())),
            "seed": seed,
            "sensor": pipe.sensor,
            "precision": mode,
            "device_type": context.device.type,
            "world_size": context.world_size,
            "train_loader": rank_loaders[0][0],
            "validation_loader": rank_loaders[0][1],
        }
        if any(profile != rank_loaders[0] for profile in rank_loaders):
            signature["rank_loaders"] = rank_loaders
        if resume_from is not None:
            saved = checkpoints.load_checkpoint(
                resume_from,
                context=context,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                signature=signature,
            )
            if saved["run_id"] != metadata["run_id"] or saved["progress"] != previous:
                raise ValueError(
                    "The source checkpoint changed during resume; retry with a stable snapshot"
                )
            state = _Cursor.from_progress(saved["progress"])
            partial = _PartialEpoch(**saved["rank_progress"])
            best_state = saved["best_model"]
            resume_rng, epoch_start_rng = saved["rng"], saved["epoch_start_rng"]
            checkpoints.restore_rng(
                resume_rng, context.device, loader, validation_loader
            )
            run_id = saved["run_id"]
        else:
            run_id = checkpoints.new_run_id(context)

    wrote_checkpoint = False

    def persist(is_best: bool = False) -> None:
        nonlocal wrote_checkpoint
        if checkpoint_dir is None:
            return
        progress = {
            **asdict(state),
            "epochs": epochs,
            "max_steps": max_steps,
            "schedule_steps": total_steps,
        }
        checkpoints.save_checkpoint(
            checkpoint_dir,
            context=context,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            signature=signature,
            progress=progress,
            best_model=best_state,
            run_id=run_id,
            is_best=is_best,
            rng=checkpoints.capture_rng(context.device, loader, validation_loader),
            epoch_start_rng=epoch_start_rng,
            rank_progress=asdict(partial),
        )
        wrote_checkpoint = True

    previous_matmul_precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        while state.epoch <= epochs and not state.stopped_early:
            if state.global_step == max_steps and not partial.samples:
                break
            network.train()
            sampler = getattr(loader, "sampler", None)
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(state.epoch - 1)
            if resume_rng is not None:
                start_rng = epoch_start_rng if state.next_batch else resume_rng
                checkpoints.restore_rng(
                    start_rng, context.device, loader, validation_loader
                )
            if tracking and not state.next_batch:
                epoch_start_rng = checkpoints.capture_rng(
                    context.device, loader, validation_loader
                )
            iterator = iter(loader)
            if resume_rng is not None:
                # Recreate sampler order and advance DataLoader workers, then
                # restore model noise and explicit loader generators at the cut.
                for _ in range(state.next_batch):
                    if next(iterator, None) is None:
                        raise ValueError(
                            "Saved batch cursor exceeds the replayed loader length"
                        )
                if state.next_batch:
                    checkpoints.restore_rng(
                        resume_rng, context.device, loader, validation_loader
                    )
                resume_rng = None
            exhausted = False
            while state.global_step != max_steps:
                try:
                    lidar, target = next(iterator)
                except StopIteration:
                    exhausted = True
                    break
                state.next_batch += 1
                lidar, target, valid = prepare_training_batch(model, lidar, target)
                optimizer.zero_grad(set_to_none=True)
                with _autocast(mode, context.device):
                    loss, _ = network(lidar, None, target, valid_range_mask=valid)
                batch_loss = loss.detach().item()
                if not math.isfinite(batch_loss):
                    raise FloatingPointError("Non-finite training loss")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    # Lightning uses zero to disable clipping.
                    settings.gradient_clip_val or math.inf,
                    error_if_nonfinite=not scaler.is_enabled(),
                )
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                current_scale = scaler.get_scale()
                if current_scale >= previous_scale:
                    partial.learning_rate = optimizer.param_groups[0]["lr"]
                    scheduler.step()
                    state.global_step += 1
                    partial.updates += 1
                elif current_scale == 0:
                    raise FloatingPointError(
                        "Gradient scaling could not recover finite gradients"
                    )
                partial.loss_sum += batch_loss * len(target)
                partial.samples += len(target)
                if (
                    save_every_steps
                    and current_scale >= previous_scale
                    and state.global_step % save_every_steps == 0
                ):
                    persist()
            loss_sum, samples = context.reduce_metrics(
                partial.loss_sum, partial.samples
            )
            if not samples:
                if state.next_batch and exhausted:
                    # A cap on an unsized loader happened to end at the epoch boundary.
                    state.epoch += 1
                    state.next_batch = 0
                    epoch_start_rng = None
                    continue
                raise ValueError("Training loader yielded no batches")
            mean_loss = loss_sum / samples
            if not math.isfinite(mean_loss):
                raise FloatingPointError("Non-finite training loss")
            val_loss = (
                _validate(model, validation_loader, context, mode)
                if validation_loader is not None
                else None
            )
            # AMP may skip every update while adapting the initial scale.
            eligible = state.global_step > 0 and val_loss is not None
            improved = eligible and (
                state.best_loss is None or val_loss < state.best_loss
            )
            if improved:
                state.best_loss, state.stale_epochs = val_loss, 0
                best_state = {
                    name: value.detach().to("cpu", copy=True)
                    for name, value in model.state_dict().items()
                }
            elif eligible:
                state.stale_epochs += 1
            result = ScratchEpochResult(
                state.epoch,
                partial.updates,
                samples,
                mean_loss,
                val_loss,
                partial.learning_rate,
                improved,
            )
            state.history.append(result)
            state.stopped_early = (
                eligible
                and not improved
                and state.stale_epochs >= settings.early_stop_patience
            )
            if exhausted or state.next_batch == _known_length(loader):
                state.epoch += 1
                state.next_batch = 0
                epoch_start_rng = None
            partial = _PartialEpoch(learning_rate=optimizer.param_groups[0]["lr"])
            try:
                context.run_on_main(
                    lambda: on_epoch_end(result) if on_epoch_end else None
                )
            finally:
                # Include callback RNG draws and commit the completed epoch
                # even when the caller uses the callback to stop this run.
                persist(is_best=improved)
            if state.global_step == max_steps:
                break
    finally:
        torch.set_float32_matmul_precision(previous_matmul_precision)
    if state.global_step == 0:
        raise FloatingPointError(
            "No optimizer update completed; check precision and gradient scale"
        )
    if not wrote_checkpoint and checkpoint_dir is not None and resume_from is not None:
        same_last = (Path(checkpoint_dir) / "last.pt").resolve() == Path(
            resume_from
        ).resolve()
        if (
            not same_last
            or epochs != previous["epochs"]
            or max_steps != previous["max_steps"]
        ):
            persist(
                is_best=bool(
                    state.history and state.history[-1].is_best and not partial.samples
                )
            )
    if best_state is not None:
        model.load_state_dict(best_state, strict=True)
    model.eval()
    return pipe, state.history
