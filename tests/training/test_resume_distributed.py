"""Two CPU ranks resume a partial epoch with different validation shard lengths."""

import json
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import DataLoader, TensorDataset

from raforge.recipes import load_recipe
from raforge.training import checkpoints, train_from_scratch
from raforge.training.distributed import DistributedContext


def _worker(rank, directory, rendezvous):
    directory = Path(directory)
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=90),
    )
    try:
        context = DistributedContext(rank, 2, torch.device("cpu"))
        windows = torch.zeros(5, 2, 32, 32)
        for i in range(5):
            windows[i, :, 9 + i, 12 + i] = 1
        dataset = TensorDataset(windows, windows[:, -1])

        def run(destination, source=None):
            train = DataLoader(
                dataset,
                batch_size=2,
                sampler=context.sampler(dataset, shuffle=True, seed=18),
            )
            validation = DataLoader(
                dataset,
                batch_size=2,
                sampler=context.sampler(
                    dataset, shuffle=False, seed=18, evaluation=True
                ),
            )
            return train_from_scratch(
                directory / "recipe.json",
                train,
                validation_loader=validation,
                epochs=2,
                distributed=context,
                seed=18,
                checkpoint_dir=destination,
                resume_from=source,
                save_every_steps=1,
            )

        reference, reference_history = run(directory / "control")
        save = checkpoints.save_checkpoint

        def stop_first(directory, **kwargs):
            save(directory, **kwargs)
            if kwargs["progress"]["global_step"] == 1:
                raise InterruptedError("test interruption")

        destination = directory / "resumed"
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(checkpoints, "save_checkpoint", stop_first)
            with pytest.raises(InterruptedError):
                run(destination)
        resumed, history = run(destination, destination / "last.pt")
        assert history == reference_history
        actual = resumed.model.state_dict()
        for name, value in reference.model.state_dict().items():
            assert torch.equal(actual[name], value)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(), reason="requires Gloo"
)
def test_mid_epoch_resume_with_uneven_validation_shards(tmp_path, make_pipeline):
    model = {
        key: value
        for key, value in make_pipeline().model.config.items()
        if not key.startswith("_")
    }
    recipe = replace(load_recipe("kradar"), model_config=model)
    (tmp_path / "recipe.json").write_text(
        json.dumps(recipe.to_dict()), encoding="utf-8"
    )
    mp.spawn(
        _worker,
        args=(str(tmp_path), (tmp_path / "rendezvous").as_uri()),
        nprocs=2,
        join=True,
    )
