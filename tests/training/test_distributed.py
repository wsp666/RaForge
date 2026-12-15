import torch
from torch.utils.data import TensorDataset

from raforge.training.distributed import DistributedContext


def test_shards_align_training_steps_and_cover_validation_once():
    dataset = TensorDataset(torch.arange(5))
    workers = [DistributedContext(rank, 2, torch.device("cpu")) for rank in range(2)]
    train = [ctx.sampler(dataset, shuffle=True, seed=42) for ctx in workers]
    assert [len(s) for s in train] == [3, 3]
    validation = [
        list(ctx.sampler(dataset, shuffle=False, seed=42, evaluation=True))
        for ctx in workers
    ]
    assert validation == [[0, 2, 4], [1, 3]]


def test_single_process_needs_no_launcher():
    with DistributedContext.from_environment("cpu") as ctx:
        assert ctx.is_main and not ctx.distributed
        assert ctx.reduce_metrics(4.5, 2) == (4.5, 2)
        assert ctx.sampler(TensorDataset(torch.ones(1)), shuffle=True, seed=0) is None
