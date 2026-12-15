"""Single-process and torchrun execution for the same sensor training recipe."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator, Sized
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import Dataset, DistributedSampler, Sampler


class _EvaluationShard(Sampler[int]):
    """Assign each validation example to exactly one process, including the tail."""

    def __init__(self, dataset: Sized, rank: int, world_size: int):
        self.indices = range(rank, len(dataset), world_size)

    def __iter__(self) -> Iterator[int]:
        return iter(self.indices)

    def __len__(self) -> int:
        return len(self.indices)


@dataclass(frozen=True)
class DistributedContext:
    rank: int
    world_size: int
    device: torch.device

    @property
    def distributed(self) -> bool:
        return self.world_size > 1

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    @classmethod
    @contextmanager
    def from_environment(
        cls, device: str | torch.device = "auto"
    ) -> Iterator[DistributedContext]:
        """Use torchrun's process layout, or reuse the caller's existing process group."""
        active = dist.is_available() and dist.is_initialized()
        rank = dist.get_rank() if active else int(os.environ.get("RANK", 0))
        size = dist.get_world_size() if active else int(os.environ.get("WORLD_SIZE", 1))
        if not 0 <= rank < size:
            raise ValueError("Expected 0 <= RANK < WORLD_SIZE")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        selected = torch.device(device)
        if size > 1 and selected.type not in {"cpu", "cuda"}:
            raise ValueError("Distributed training supports CUDA (NCCL) or CPU (Gloo)")
        previous = None
        if selected.type == "cuda":
            previous = torch.cuda.current_device()
            if size > 1:
                local = int(os.environ.get("LOCAL_RANK", previous))
                if selected.index is not None and selected.index != local:
                    raise ValueError(
                        "Use --device cuda with torchrun to bind each worker to LOCAL_RANK"
                    )
                selected = torch.device("cuda", local)
            elif selected.index is None:
                selected = torch.device("cuda", previous)
            torch.cuda.set_device(selected)
        owned = False
        try:
            if size > 1 and not active:
                dist.init_process_group(
                    backend="nccl" if selected.type == "cuda" else "gloo"
                )
                owned = True
            yield cls(rank=rank, world_size=size, device=selected)
        finally:
            if owned:
                dist.destroy_process_group()
            if previous is not None:
                torch.cuda.set_device(previous)

    def wrap(
        self, model: nn.Module, *, find_unused_parameters: bool = True
    ) -> nn.Module:
        if not self.distributed:
            return model
        devices = [self.device.index] if self.device.type == "cuda" else None
        return DistributedDataParallel(
            model, device_ids=devices, find_unused_parameters=find_unused_parameters
        )

    def sampler(
        self, dataset: Dataset, *, shuffle: bool, seed: int, evaluation: bool = False
    ) -> Sampler[int] | None:
        if not self.distributed:
            return None
        if evaluation:
            return _EvaluationShard(dataset, self.rank, self.world_size)
        return DistributedSampler(
            dataset, self.world_size, self.rank, shuffle=shuffle, seed=seed
        )

    def reduce_metrics(self, loss_sum: float, samples: int) -> tuple[float, int]:
        if not self.distributed:
            return loss_sum, samples
        device = self.device if dist.get_backend() == "nccl" else "cpu"
        totals = torch.tensor([loss_sum, samples], dtype=torch.float64, device=device)
        dist.all_reduce(totals)
        total_loss, total_samples = totals.tolist()
        return total_loss, int(total_samples)

    def run_on_main(self, action: Callable[[], None]) -> None:
        """Execute once on rank zero and propagate an I/O or callback error to all ranks."""
        if not self.distributed:
            action()
            return
        status = [None]
        cause = None
        if self.is_main:
            try:
                action()
            except Exception as error:
                status[0] = f"{type(error).__name__}: {error}"
                cause = error
        dist.broadcast_object_list(status, src=0)
        if status[0] is not None:
            raise RuntimeError(f"Rank zero failed: {status[0]}") from cause

    def barrier(self) -> None:
        if self.distributed:
            devices = [self.device.index] if dist.get_backend() == "nccl" else None
            dist.barrier(device_ids=devices)
