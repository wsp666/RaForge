---
license: mit
library_name: raforge
tags:
  - lidar
  - radar
  - diffusion
  - safetensors
  - autonomous-driving
---

# [RaForge: Physics-Structured Prior-Modulated Diffusion for LiDAR-to-Radar Simulation](https://shengpeng.wang/raforge/)

RaForge synthesizes a range–azimuth radar intensity map from two consecutive LiDAR occupancy frames. A learned range and azimuth response spreads sparse reflector peaks into an echo prior. The diffusion model predicts a residual around this prior, with directional noise shaped by the same response kernels.

## Choose the target radar

Use the sensor ID for the **radar you want to simulate**. Each subdirectory contains its own `config.json` and FP32 `model.safetensors` (167.1 MiB). The package loads the matching pair and verifies the weights against the checksum in the configuration.

| Training data · sensor ID | Radar hardware | Inference weights |
| --- | --- | --- |
| K-Radar · `kradar` | RETINA-4ST | `kradar/model.safetensors` |
| RaDelft · `radelft` | Texas Instruments MMWCAS-RF-EVM | `radelft/model.safetensors` |

[Model files](./checkpoints.json) · [SHA-256 checksums](./SHA256SUMS)


## Install RaForge

From a Python 3.10+ environment, install the inference package and keep the source checkout as your working directory. A CUDA-compatible PyTorch build enables GPU inference.

```bash
git clone https://github.com/wsp666/RaForge.git
cd RaForge
python -m pip install .
```

From the RaForge source checkout, fetch the weights into the matching sensor directories. Both examples load these local bundles by default.

```bash
hf download ShengpengWang/RaForge --revision "${RAFORGE_REVISION:-main}" --include "*/model.safetensors" --local-dir hub
(cd hub && sha256sum -c SHA256SUMS)
export RAFORGE_MODEL="$PWD/hub"
```

## Inference with Python

This example uses a synthetic reflector that moves one range bin between two frames. It loads each radar by sensor ID and saves the resulting spectrum as a separate NumPy file.

```python
import os
from pathlib import Path

import numpy as np
import torch
from raforge import RaForgePipeline

source = os.environ.get("RAFORGE_MODEL", "./hub")
revision = os.environ.get("RAFORGE_REVISION", "main")
device = "cuda" if torch.cuda.is_available() else "cpu"
output = Path("runs/hub-python")
output.mkdir(parents=True, exist_ok=True)

lidar = torch.zeros(2, 128, 128)
lidar[0, 47, 64] = 1
lidar[1, 48, 64] = 1

for sensor in ("kradar", "radelft"):
    pipe = RaForgePipeline.from_pretrained(source, sensor=sensor, revision=revision).to(
        device
    )
    radar = pipe(lidar, num_inference_steps=16, seed=0)
    np.save(output / f"{sensor}.npy", radar.cpu().numpy(), allow_pickle=False)
    print(sensor, tuple(radar.shape))  # (1, 128, 128)
```

## Inference with the CLI

Generate a small synthetic dataset from the source checkout, inspect each sensor's weights, then predict on the same two evaluation windows. To process your own acquisition, replace `eval_lidar.npy` with windows aligned to that sensor.

```bash
model="${RAFORGE_MODEL:-./hub}"
revision="${RAFORGE_REVISION:-main}"
data="runs/hub-demo/data"
python examples/make_demo_data.py --output "$data"

for sensor in kradar radelft; do
  raforge inspect --model "$model" --sensor "$sensor" --revision "$revision" --verify-weights
  raforge predict --model "$model" --sensor "$sensor" --revision "$revision" \
    --input "$data/eval_lidar.npy" --output "runs/hub-demo/$sensor.npy" \
    --steps 16 --seed 0 --batch-size 1
done
```

## Input and output

- **Input** — A float tensor or NumPy array of shape `(2, 128, 128)` or `(batch, 2, 128, 128)`. Order the frames from oldest to newest. The last two axes are range and azimuth. Scale each frame to `[0, 1]` over valid cells, mapping constant frames to zero. Rows 0 through 5 are masked.
- **Output** — A float tensor of shape `(batch, 128, 128)` for the most recent LiDAR frame. Values represent frame-relative radar intensity in `[0, 1]`. Per-frame normalization removes the absolute power scale.
- **Sampling** — The released configuration uses 16 deterministic denoising steps on a 100-step cosine training schedule. The seed controls the draw of the initial directional noise.

For sensor-aligned occupancy slices in the training acquisition's native bin order, `raforge.preprocessing.prepare_ra_grid(frames, sensor="kradar")` applies the checkpoint's crop or resize, range mask and per-frame normalization. Supply `sensor="radelft"` for the RaDelft grid.
