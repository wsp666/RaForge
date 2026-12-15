import pytest
import torch

from raforge.model import DirectionalPriorScheduler


def test_velocity_recovers_residual_and_source_noise():
    scheduler = DirectionalPriorScheduler(num_train_timesteps=100)
    residual = torch.linspace(-1, 1, 24).reshape(3, 1, 2, 4)
    noise = torch.cos(residual)
    time = torch.tensor([0, 49, 99])
    sample = scheduler.add_noise(residual, noise, time)
    velocity = scheduler.get_velocity(residual, noise, time)
    recovered, source = scheduler.recover_residual_and_noise(sample, velocity, time)
    torch.testing.assert_close(recovered, residual)
    torch.testing.assert_close(source, noise)


def test_local_sampling_schedule_preserves_shared_scheduler_state():
    scheduler = DirectionalPriorScheduler(num_train_timesteps=100)
    scheduler.set_timesteps(8)
    shared = scheduler.timesteps.clone()
    schedule = scheduler.inference_timesteps(16)
    assert schedule.tolist() == [
        99,
        92,
        86,
        79,
        73,
        66,
        59,
        53,
        46,
        40,
        33,
        26,
        20,
        13,
        7,
        0,
    ]
    torch.testing.assert_close(scheduler.timesteps, shared)
    with pytest.raises(ValueError, match="num_inference_steps"):
        scheduler.inference_timesteps(101)
