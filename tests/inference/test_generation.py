"""Bundle and CLI contracts, exercised with a small model and no network."""

import numpy as np
import pytest
import torch

from raforge import RaForgePipeline
from raforge.cli import main


@pytest.fixture(scope="module")
def pipeline(tiny_model):
    return RaForgePipeline(tiny_model, sensor="test")


@pytest.fixture
def windows():
    lidar = torch.zeros(2, 2, 32, 32)
    lidar[0, :, 12, 11] = 1
    lidar[1, :, 26, 26] = 1
    return lidar


def test_batched_inference_matches_direct_sampler(pipeline, windows):
    valid = torch.ones_like(windows, dtype=torch.bool)
    valid[..., :4, :] = False
    valid[1, :, 24:, :] = False
    prediction = pipeline(windows.numpy(), valid_range_mask=valid, seed=19)
    expected = pipeline.model.sample(
        windows.masked_fill(~valid, 0), valid_range_mask=valid, seed=19
    )
    torch.testing.assert_close(
        prediction, expected["ra_intensity"].masked_fill(~valid[:, -1], 0)
    )
    assert prediction.shape == (2, 32, 32)
    assert torch.all((prediction >= 0) & (prediction <= 1))
    assert not torch.equal(
        prediction, pipeline(windows, valid_range_mask=valid, seed=20)
    )
    repeated = pipeline(
        windows, valid_range_mask=valid, generator=torch.Generator().manual_seed(19)
    )
    torch.testing.assert_close(repeated, prediction)


def test_bundle_and_cli_roundtrip(tmp_path, pipeline, windows, monkeypatch):
    sensor_dir = tmp_path / "test"
    pipeline.save_pretrained(sensor_dir)
    local = RaForgePipeline.from_pretrained(sensor_dir)
    expected = pipeline(windows[0], seed=4)
    torch.testing.assert_close(local(windows[:1], seed=4), expected)
    requests = []

    def cached_snapshot(**kwargs):
        requests.append(kwargs)
        return str(tmp_path)

    monkeypatch.setattr("huggingface_hub.snapshot_download", cached_snapshot)
    loaded = RaForgePipeline.from_pretrained(
        "org/test-model", sensor="test", revision="abc", local_files_only=True
    )
    assert loaded.sensor == "test"
    assert requests == [
        {
            "repo_id": "org/test-model",
            "allow_patterns": ["test/config.json", "test/model.safetensors"],
            "revision": "abc",
            "local_files_only": True,
            "token": None,
        }
    ]
    lidar_path, output_path = tmp_path / "lidar.npy", tmp_path / "radar.npy"
    np.save(lidar_path, windows[0].numpy())
    main(
        [
            "predict",
            "--model",
            str(tmp_path),
            "--sensor",
            "test",
            "--input",
            str(lidar_path),
            "--output",
            str(output_path),
            "--device",
            "cpu",
            "--seed",
            "4",
        ]
    )
    np.testing.assert_allclose(np.load(output_path), expected.numpy())
    with pytest.raises(FileExistsError):
        pipeline.save_pretrained(sensor_dir)
    with (sensor_dir / "model.safetensors").open("ab") as stream:
        stream.write(b"damaged")
    with pytest.raises(ValueError, match="checksum"):
        RaForgePipeline.from_pretrained(sensor_dir)


def test_invalid_inputs(pipeline, windows):
    with pytest.raises(ValueError, match="LiDAR batch"):
        pipeline(windows[:, :1])
    with pytest.raises(ValueError, match="finite"):
        pipeline(torch.full_like(windows, torch.nan))
    with pytest.raises(ValueError, match="finite"):
        pipeline(windows * 2)
    with pytest.raises(ValueError, match="boolean"):
        pipeline(windows, valid_range_mask=windows)
    with pytest.raises(ValueError, match="sensor"):
        RaForgePipeline.from_pretrained("some/remote", sensor="../escape")
