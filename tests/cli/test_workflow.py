import json

import numpy as np

from raforge.cli import main


def test_prepare_then_evaluate(tmp_path, capsys):
    raw = np.zeros((2, 2, 256, 256), dtype=np.float32)
    raw[:, :, 100:102, 80:82] = 1
    src, dst = tmp_path / "raw.npy", tmp_path / "lidar.npy"
    radar = tmp_path / "measured.npy"
    np.save(src, raw)
    main(["prepare", "--sensor", "radelft", "--input", str(src), "--output", str(dst)])
    lidar = np.load(dst)
    assert np.all(lidar[:, :, 50, 40] == 1)
    np.save(radar, lidar[:, -1])
    capsys.readouterr()
    main(
        [
            "evaluate",
            "--predictions",
            str(radar),
            "--targets",
            str(radar),
            "--lidar",
            str(dst),
            "--batch-size",
            "1",
        ]
    )
    result = json.loads(capsys.readouterr().out)
    assert result == {"d_rp": 0.0, "frames": 2, "peaks": 2, "s_l": 1.0}
