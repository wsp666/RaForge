"""Exercise the dataset-free walkthrough with the same inputs as the public CLI."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from raforge.evaluation import SceneEvaluator


def test_make_demo_data(tmp_path):
    script = Path(__file__).resolve().parents[2] / "examples" / "make_demo_data.py"
    subprocess.run([sys.executable, str(script), "--output", str(tmp_path)], check=True)
    windows = []
    for split, count in (("train", 4), ("val", 2), ("eval", 2)):
        lidar = np.load(tmp_path / f"{split}_lidar.npy", allow_pickle=False)
        target = np.load(tmp_path / f"{split}_targets.npy", allow_pickle=False)
        assert lidar.shape == (count, 2, 128, 128)
        assert target.shape == (count, 128, 128)
        assert lidar.dtype == target.dtype == np.float32
        assert np.isfinite(target).all() and target.min() == 0 and target.max() == 1
        assert not target[:, :6].any()
        windows.extend(window.tobytes() for window in lidar)
        evaluator = SceneEvaluator()
        radar = torch.from_numpy(target)
        evaluator.update(radar, radar, torch.from_numpy(lidar))
        assert evaluator.compute().peaks >= count
    assert len(set(windows)) == len(windows)
