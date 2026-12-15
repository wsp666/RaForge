<h1 align="center"><a href="https://shengpeng.wang/raforge/">RaForge: Physics-Structured Prior-Modulated Diffusion for LiDAR-to-Radar Simulation</a></h1>

<p align="center">
  <a href="pyproject.toml"><img alt="Requires Python 3.10 or later" src="assets/badges/python.svg"></a>
  <a href="pyproject.toml"><img alt="Requires PyTorch 2.4 or later" src="assets/badges/pytorch.svg"></a>
  <a href="LICENSE"><img alt="MIT license" src="assets/badges/license.svg"></a>
</p>

<p align="center">
  <a href="#system-architecture">Method</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#model-zoo">Model zoo</a> ·
  <a href="#sampling-gallery">Gallery</a> ·
  <a href="#train-from-scratch">Training</a> ·
  <a href="#inference-and-evaluation">Evaluation</a> ·
  <a href="#python-api">Python API</a>
</p>

<p align="center">
  <img width="49%" src="assets/kradar.gif" alt="K-Radar echo response and generated spectrum with a moving divider">
  <img width="49%" src="assets/radelft.gif" alt="RaDelft echo response and generated spectrum with a moving divider">
</p>

<p align="center">Both models see the same synthetic LiDAR window. The divider reveals the learned echo response on the left and the generated radar spectrum on the right.</p>

## System architecture

RaForge takes **two registered LiDAR occupancy grids** and generates a **128 × 128 range–azimuth intensity map** for the latest frame. The left panel shows how raw point clouds are projected onto the radar grid used by the model.

<p align="center">
  <a href="assets/raforge-architecture.pdf"><img width="100%" src="assets/raforge-architecture.png" alt="LiDAR is projected onto the radar grid. Learned range and azimuth responses spread sparse reflectors into an echo prior. The prior centers a structured diffusion source from which a velocity denoiser generates the radar spectrum."></a>
</p>

<p align="center"><a href="assets/raforge-architecture.pdf">Open vector PDF</a> · <a href="docs/architecture.md">Explore the implementation</a></p>

| [Reflector-to-Echo Response Lifting](src/raforge/model/priors/control.py) | [Prior-Modulated Diffusion](src/raforge/model/diffusion/scheduler.py) |
| --- | --- |
| A reflector contributes energy across neighboring radar bins. Learned kernels capture how far that response spreads along range and azimuth, turning sparse LiDAR support into a dense echo prior. | The prior sets the center of the diffusion source. The same kernels shape its noise, and a velocity-predicting U-Net refines the residual around the expected echoes. |

## Quickstart

Install RaForge into a Python 3.10+ environment. For CUDA, install a PyTorch build compatible with your driver first. CPU execution is supported.

```bash
git clone https://github.com/wsp666/RaForge.git
cd RaForge
python -m pip install --upgrade pip
python -m pip install -e .
raforge sensors
```

**Try both sensors on a small synthetic dataset.** The example creates four training pairs, two validation pairs and two evaluation pairs. Each model starts from fresh parameters, takes two optimizer steps, then exports and reloads its weights for inference and scoring.

```bash
python examples/make_demo_data.py --output runs/demo-data
d=runs/demo-data

for sensor in kradar radelft; do
  model="runs/demo-models/$sensor"
  raforge train --recipe "$sensor" \
    --lidar "$d/train_lidar.npy" --targets "$d/train_targets.npy" \
    --val-lidar "$d/val_lidar.npy" --val-targets "$d/val_targets.npy" \
    --max-steps 2 --batch-size 1 --num-workers 0 --precision 32-true \
    --output "$model"

  raforge predict --model "$model" --input "$d/eval_lidar.npy" \
    --output "runs/demo-$sensor.npy" --steps 16 --seed 0 --batch-size 1
  raforge evaluate --predictions "runs/demo-$sensor.npy" \
    --targets "$d/eval_targets.npy" --lidar "$d/eval_lidar.npy"
done
```

Each `runs/demo-models/<sensor>/` contains `config.json` and `model.safetensors`. Choose a fresh output directory for each training run. To try pretrained inference with a synthetic LiDAR window, run the [Python example](#python-api).

## Model zoo

Select the sensor that acquired the target radar data. The `sensor` argument picks that board's configuration and FP32 inference weights from the same model repository. [Hugging Face · ShengpengWang/RaForge](https://huggingface.co/ShengpengWang/RaForge) · [Model card](hub/README.md)

| Sensor | Radar hardware | Inference weights |
| --- | --- | --- |
| K-Radar · `kradar` | RETINA-4ST | `kradar/model.safetensors` |
| RaDelft · `radelft` | Texas Instruments MMWCAS-RF-EVM | `radelft/model.safetensors` |

Both weight files are named `model.safetensors` and each is 167.1 MiB. Keep each weight file beside its own `config.json` when downloading locally. RaForge checks the weight digest on load. [Model files](hub/checkpoints.json) · [SHA-256 checksums](hub/SHA256SUMS)

<details>
<summary><strong>Download both sensors for offline inference</strong></summary>

Download the weights alongside the sensor configurations in this checkout. Both the [Python example](#python-api) and [CLI commands](#inference-and-evaluation) use this directory by default.

```bash
hf download ShengpengWang/RaForge --revision "${RAFORGE_REVISION:-main}" --include "*/model.safetensors" --local-dir hub
(cd hub && sha256sum -c SHA256SUMS)
export RAFORGE_MODEL="$PWD/hub"
```

</details>

### Sampling gallery

![K-Radar checkpoint sampling from a synthetic two-frame LiDAR window. The animation shows the input, echo prior and evolving radar spectrum.](assets/echo-formation.gif)

**Inside a K-Radar sample.** Watch the learned echo prior and the spectrum across 16 denoiser evaluations on a synthetic LiDAR window. Intermediate states are mapped to the display intensity range. [Reproduce the animation](examples/visualize_sampling.py)

<details>
<summary><strong>Compare K-Radar and RaDelft on the same LiDAR input</strong></summary>

![The same synthetic LiDAR window alongside radar spectra generated by the K-Radar and RaDelft checkpoints](assets/sensor-comparison.png)

The input window and sampling seed are held fixed. Each panel on the right shows the spectrum generated by its labeled sensor checkpoint. [Reproduce the comparison](examples/compare_sensors.py)

</details>

## Train from scratch

Choose a sensor recipe and supply paired arrays. Each recipe defines the network, initial response kernels and optimization settings. Training runs offline, and the selected model loads directly with `raforge predict`. [Resume an interrupted run](#resume-training) · [Fine-tune an existing model](docs/training-and-evaluation.md#fine-tune-a-released-model)

### Prepare paired arrays

Use a separate directory for each acquisition. Place the normalized arrays below in `data/kradar/` and `data/radelft/`. Each target is the measured radar spectrum aligned with the **second** LiDAR frame. The `eval_*` pair in this example represents one held-out scene.

| Files | Shape | Contents |
| --- | --- | --- |
| `{train,val,eval}_lidar.npy` | `(N, 2, 128, 128)` | Two chronological LiDAR occupancy frames, axes ordered range then azimuth |
| `{train,val,eval}_targets.npy` | `(N, 128, 128)` | Last-frame radar intensity, normalized independently to `[0, 1]` |

For native scalar RA slices, apply the [sensor profile](src/raforge/sensors/presets) to **both modalities** before stacking the arrays. `raforge prepare --sensor kradar --input native.npy --output aligned.npy` handles leading sample and time axes. Both profiles mask range rows 0–5. Register and order the native axes before applying the profile. Keep overlapping temporal windows together when splitting the data.

### Launch both sensor recipes

```bash
for sensor in kradar radelft; do
  d="data/$sensor"
  raforge train --recipe "$sensor" \
    --lidar "$d/train_lidar.npy" --targets "$d/train_targets.npy" \
    --val-lidar "$d/val_lidar.npy" --val-targets "$d/val_targets.npy" \
    --output "runs/from-scratch/$sensor"
done
```

Both recipes use AdamW with learning rate `1e-4`, weight decay `1e-5`, a 1,000-update linear warmup and cosine decay to `1e-6`. The trainer computes the schedule length from the actual loader and training budget. Batch size is per process. Supplying validation arrays enables minimum-loss selection and early stopping. With training arrays alone, the exported bundle contains the final model.

### Resume training

| Artifact under `runs/from-scratch/` | When it is written | What to use it for |
| --- | --- | --- |
| `<sensor>.checkpoints/last.pt` | At training boundaries, plus every N optimizer updates with `--save-every-steps N` | Continue from the latest saved batch |
| `<sensor>.checkpoints/best.pt` | When validation loss reaches a new minimum | Continue from the selected model **and its matching optimizer state** |
| `<sensor>/` | At the end of training | Load the selected weights with `raforge predict` |

After an interruption, pass the same arrays and output path. The checkpoint supplies the recipe, precision, batch size, seed and training limits. Set `sensor=radelft` to resume the RaDelft run.

```bash
sensor=kradar
d="data/$sensor"
raforge train --resume \
  --lidar "$d/train_lidar.npy" --targets "$d/train_targets.npy" \
  --val-lidar "$d/val_lidar.npy" --val-targets "$d/val_targets.npy" \
  --output "runs/from-scratch/$sensor" --save-every-steps 500
```

Use `--save-every-steps 500` on the **initial command** as well if you want recovery points from the start. To resume from the validation minimum, replace `--resume` with `--resume "runs/from-scratch/$sensor.checkpoints/best.pt"`. For distributed training, relaunch with the same number of processes. [Checkpoint contents and Python API](docs/training-and-evaluation.md#resume-from-a-checkpoint)

<details>
<summary><strong>Multi-GPU training and custom recipes</strong></summary>

Use one process per GPU on a single node. Set `NPROC` to your available GPU count.

```bash
sensor=radelft
d="data/$sensor"
NPROC=2
python -m torch.distributed.run --standalone --nproc-per-node="$NPROC" -m raforge train \
  --recipe "$sensor" --device cuda \
  --lidar "$d/train_lidar.npy" --targets "$d/train_targets.npy" \
  --val-lidar "$d/val_lidar.npy" --val-targets "$d/val_targets.npy" \
  --output "runs/distributed/$sensor"
```

Validation frames are sharded once across ranks. Rank zero writes the selected bundle. To change the architecture or learning-rate schedule, copy a linked recipe JSON, edit it and pass its path to `--recipe`. For a bounded local run, use `--max-steps`. For CPU training, use `--device cpu --precision 32-true`.

</details>

## Inference and evaluation

**Load pretrained weights and score a held-out scene.** Install RaForge using the [quickstart](#quickstart) and prepare the [sensor-specific arrays](#prepare-paired-arrays). The CLI reads LiDAR windows in batches and writes a float32 `(N, 128, 128)` NumPy array per sensor. [Download the weights](#model-zoo) before running the commands.

```bash
model="${RAFORGE_MODEL:-./hub}"
revision="${RAFORGE_REVISION:-main}"
for sensor in kradar radelft; do
  d="data/$sensor"
  output="runs/predictions/$sensor.npy"
  raforge inspect --model "$model" --revision "$revision" --sensor "$sensor" --verify-weights
  raforge predict --model "$model" --revision "$revision" --sensor "$sensor" \
    --input "$d/eval_lidar.npy" --output "$output" \
    --steps 16 --seed 0 --batch-size 1
  raforge evaluate --predictions "$output" --targets "$d/eval_targets.npy" \
    --lidar "$d/eval_lidar.npy" --batch-size 2
done
```

To score a newly trained model on the same scene, set `RAFORGE_MODEL=runs/from-scratch` before running the commands and select a new output filename. Repeat per scene. The evaluator prints JSON with four fields.

| Field | Interpretation |
| --- | --- |
| `frames`, `peaks` | Numbers of evaluated frames and eligible measured-radar peaks |
| `d_rp` ↓ | Response-profile distance, averaged over peaks. A scene without eligible peaks yields `null`. |
| `s_l` ↑ | Local structural similarity around LiDAR support, averaged over frames |

## Python API

**Try both boards with one LiDAR window.** Install the package and [download the weights](#model-zoo). The example creates a moving reflector in memory and saves one predicted spectrum per sensor.

```python
import os
from pathlib import Path

import numpy as np
import torch
from raforge import RaForgePipeline

source = os.environ.get("RAFORGE_MODEL", "./hub")
revision = os.environ.get("RAFORGE_REVISION")
device = "cuda" if torch.cuda.is_available() else "cpu"
output = Path("runs/pretrained")
output.mkdir(parents=True, exist_ok=True)
lidar = torch.zeros(2, 128, 128)  # time, range, azimuth
lidar[0, 47, 64] = 1
lidar[1, 48, 64] = 1

for sensor in ("kradar", "radelft"):
    pipe = RaForgePipeline.from_pretrained(source, sensor=sensor, revision=revision).to(
        device
    )
    radar = pipe(lidar, num_inference_steps=16, seed=0)
    np.save(output / f"{sensor}.npy", radar.cpu().numpy(), allow_pickle=False)
    print(sensor, tuple(radar.shape))  # (1, 128, 128) for each sensor
```

For real data, replace `lidar` with two chronological, registered occupancy grids from the selected sensor profile. The output represents relative radar intensity for the second frame.

| If you want to… | Entry point |
| --- | --- |
| Train from fresh parameters on your DataLoader | `raforge.training.train_from_scratch` · [Training guide](docs/training-and-evaluation.md) |
| Fine-tune an existing checkpoint | `raforge finetune` · [Fine-tuning and export](docs/training-and-evaluation.md#fine-tune-a-released-model) |
| Add a radar, encoder or response model | [Architecture and public APIs](docs/architecture.md) |
| Reproduce the README visuals | [Sampling trajectory](examples/visualize_sampling.py) · [Sensor comparison](examples/compare_sensors.py) |

Install `python -m pip install -e '.[examples]'` before running the visualization scripts. For development, install `python -m pip install -e '.[dev]'` and run `python -m pytest`. The [CI workflow](.github/workflows/ci.yml) builds the package and exercises CPU tests. Source code is distributed under the [MIT License](LICENSE).
