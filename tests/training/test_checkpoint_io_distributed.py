from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from raforge.training.checkpoints import (
    capture_rng,
    load_checkpoint,
    new_run_id,
    restore_rng,
    save_checkpoint,
)
from raforge.training.distributed import DistributedContext


def _worker(rank, rendezvous, directory):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=45),
    )
    try:
        context = DistributedContext(rank, 2, torch.device("cpu"))
        run_id = new_run_id(context)
        model = torch.nn.Linear(2, 1)
        with torch.no_grad():
            model.weight.fill_(rank)
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1)
        base = dict(
            context=context,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=None,
        )
        torch.manual_seed(45 + rank)
        rng = capture_rng("cpu", [])
        expected = torch.rand(7)
        arguments = dict(
            run_id=run_id,
            signature={"config": 3},
            progress={"epoch": 1},
            best_model=None,
            rng=rng,
            epoch_start_rng=rng,
            rank_progress={"rank": rank},
        )
        save_checkpoint(directory, **base, **arguments)
        path = Path(directory) / "last.pt"
        saved = load_checkpoint(path, **base, signature={"config": 3})
        assert saved["rank_progress"] == {"rank": rank}
        assert saved["run_id"] == run_id
        assert torch.all(model.weight == 0)
        restore_rng(saved["rng"], "cpu", [])
        torch.testing.assert_close(expected, torch.rand(7), rtol=0, atol=0)
        # Fail only on rank one at load. Both ranks must leave the collective.
        with pytest.raises(RuntimeError, match="rank 1.*signature mismatch"):
            load_checkpoint(path, **base, signature={"config": 3 + rank})
        # Rank zero alone encounters an I/O error when given a file as directory.
        with pytest.raises(RuntimeError, match="Rank zero failed"):
            save_checkpoint(path, **base, **arguments)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(), reason="Gloo unavailable"
)
def test_two_workers_keep_separate_rng_and_share_io_errors(tmp_path):
    rendezvous = (tmp_path / "rendezvous").as_uri()
    mp.spawn(_worker, args=(rendezvous, str(tmp_path / "checkpoints")), nprocs=2)
