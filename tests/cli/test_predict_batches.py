"""Streaming CLI inference with an ordered partial batch and a single RNG stream."""

import numpy as np
import pytest
import torch

from raforge.cli import main
from raforge.inference import RaForgePipeline


@pytest.fixture
def pipe(make_pipeline, monkeypatch):
    pipeline = make_pipeline()
    monkeypatch.setattr(
        RaForgePipeline, "from_pretrained", lambda *args, **kwargs: pipeline
    )
    return pipeline


def test_streamed_rng_masks_and_partial_batch(tmp_path, pipe):
    windows = np.zeros((5, 2, 32, 32), dtype=np.float32)
    for index in range(5):
        windows[index, :, 13 + index, 15] = 1
    masks = np.ones(windows.shape, dtype=bool)
    masks[1, :, :, -10:] = False
    masks[4, :, 16:, :] = False
    flow = np.zeros((5, 1, 2, 32, 32), dtype=np.float32)
    for name, value in (("lidar", windows), ("mask", masks), ("flow", flow)):
        np.save(tmp_path / f"{name}.npy", value, allow_pickle=False)
    out = tmp_path / "out.npy"
    main(
        [
            "predict",
            "--model",
            "mock",
            "--device",
            "cpu",
            "--batch-size",
            "2",
            "--seed",
            "33",
            "--input",
            str(tmp_path / "lidar.npy"),
            "--output",
            str(out),
            "--mask",
            str(tmp_path / "mask.npy"),
            "--flow",
            str(tmp_path / "flow.npy"),
        ]
    )
    generator = torch.Generator().manual_seed(33)
    expected = torch.cat(
        [
            pipe(
                windows[i : i + 2],
                valid_range_mask=masks[i : i + 2],
                lidar_flow=flow[i : i + 2],
                generator=generator,
            )
            for i in range(0, 5, 2)
        ]
    )
    torch.testing.assert_close(
        torch.from_numpy(np.load(out, allow_pickle=False)), expected
    )


@pytest.mark.parametrize("batched", [False, True])
def test_single_window_or_full_batch_matches_original_cli(tmp_path, pipe, batched):
    lidar = np.zeros((2, 32, 32), dtype=np.float32)
    lidar[:, 18, 18] = 1
    mask = np.ones_like(lidar, dtype=bool)
    mask[-1, :, -4:] = False
    if batched:
        lidar = np.stack([lidar, lidar])
        mask = mask[-1]  # A static spatial mask shared by both items.
    np.save(tmp_path / "input.npy", lidar)
    np.save(tmp_path / "mask.npy", mask)
    args = [
        "predict",
        "--model",
        "mock",
        "--device",
        "cpu",
        "--mask",
        str(tmp_path / "mask.npy"),
        "--input",
        str(tmp_path / "input.npy"),
        "--output",
        str(tmp_path / "out.npy"),
    ]
    main(args)
    expected = np.load(tmp_path / "out.npy")
    main([*args, "--batch-size", "2"])
    np.testing.assert_array_equal(np.load(tmp_path / "out.npy"), expected)


def test_late_failure_leaves_existing_output_intact(tmp_path, pipe):
    lidar = np.zeros((3, 2, 32, 32), dtype=np.float32)
    lidar[-1, 1, 15, 15] = np.nan
    np.save(tmp_path / "input.npy", lidar)
    out = tmp_path / "out.npy"
    np.save(out, np.array([17], dtype=np.float32))
    with pytest.raises(SystemExit):
        main(
            [
                "predict",
                "--model",
                "mock",
                "--device",
                "cpu",
                "--batch-size",
                "2",
                "--input",
                str(tmp_path / "input.npy"),
                "--output",
                str(out),
            ]
        )
    assert np.load(out).tolist() == [17]
    assert set(tmp_path.iterdir()) == {out, tmp_path / "input.npy"}
