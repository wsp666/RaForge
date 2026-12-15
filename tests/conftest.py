"""A small real model for tests that exercise inference, I/O and training."""

import pytest


@pytest.fixture(scope="module")
def make_pipeline():
    import torch

    from raforge import RaForgeModel, RaForgePipeline

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(2)

    def create(sensor: str = "test") -> RaForgePipeline:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            model = RaForgeModel(
                sample_size=(32, 32),
                window_size=2,
                base_channels=16,
                condition_dim=32,
                spatial_embed_dims=(16, 32, 48),
                spatial_num_heads=(4, 4, 4),
                range_kernel_size=15,
                azimuth_kernel_size=15,
                block_out_channels=(16, 32),
                layers_per_block=1,
                spatial_projected_input_channels=8,
                spatial_pyramid_channels=(8, 16),
                invalid_range_rows=4,
                num_inference_steps=2,
            )
        return RaForgePipeline(model, sensor=sensor)

    try:
        yield create
    finally:
        torch.set_num_threads(previous_threads)


@pytest.fixture(scope="module")
def tiny_model(make_pipeline):
    return make_pipeline().model
