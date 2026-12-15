# Training and evaluation

## Train from a sensor recipe

`raforge train` constructs the radar model from its recipe, applies the specified kernel initializers and optimizes fresh parameters. The named recipes are [K-Radar](../src/raforge/recipes/presets/kradar.json) and [RaDelft](../src/raforge/recipes/presets/radelft.json). See the [complete CLI walkthrough](../README.md#train-from-scratch).

The Python entry point accepts paired, re-iterable train and validation loaders. Set the batch size on the loader.

```python
from raforge.recipes import load_recipe
from raforge.training import train_from_scratch

recipe = load_recipe("radelft")
pipe, history = train_from_scratch(
    recipe,
    train_loader,
    validation_loader=val_loader,
    device="cuda",
    checkpoint_dir="runs/radelft.checkpoints",
    save_every_steps=500,
)
pipe.save_pretrained("runs/radelft")
```

With validation, the returned pipeline uses the minimum-loss model. With training arrays alone, it uses the final model. The CLI also exports this pipeline as a deployable sensor bundle.

### Resume from a checkpoint

The CLI writes training snapshots to a sibling directory named `<output>.checkpoints`. Use `--checkpoint-dir PATH` to choose a different location. Keep the run directory on storage accessible to all training ranks. Each snapshot contains the current weights, AdamW moments and parameter groups, warmup/cosine scheduler state, precision mode and FP16 gradient scaler. It also stores the data cursor, validation history and random streams for resuming training.

- **Latest.** `--resume` selects `last.pt`. Set `--save-every-steps N` on each invocation for intermediate recovery points. An interruption replays work after the most recent completed save.
- **Best.** `--resume PATH/best.pt` restores the full training state at the minimum validation loss. A run without a validation loader writes `last.pt` and exports its final weights. A standalone `last.pt` retains previously selected inference weights even if you move it away from its sibling.
- **Reproducibility.** Use the original arrays, loader settings, precision, device type and number of ranks. The CLI restores the batch order and noise streams. Custom loaders must reproduce their ordering and transforms when iterated after restarting. For bitwise comparisons on CUDA, enable deterministic PyTorch kernels and use the same hardware and software.

In Python, pass the checkpoint and output directory explicitly. The returned history includes entries from before the interruption.

```python
pipe, history = train_from_scratch(
    recipe,
    train_loader,
    validation_loader=val_loader,
    device="cuda",
    checkpoint_dir="runs/radelft.checkpoints",
    resume_from="runs/radelft.checkpoints/last.pt",
    save_every_steps=500,
)
```

## Fine-tune a released model

Prepare two aligned NumPy arrays. The LiDAR array has shape `(N, 2, 128, 128)` and the radar target array has shape `(N, 128, 128)`. For example `i`, the target is the measured spectrum at the time of the **second** LiDAR frame. Align each pair in the target radar frame. Use `raforge.sensors.prepare_ra_grid` on each modality's scalar RA slices to reproduce the released sensor's preprocessing.

```sh
raforge finetune --weights hub/kradar \
    --lidar train_lidar.npy --targets train_radar.npy \
    --output runs/kradar-tuned --batch-size 1 --lr 1e-5
```

The CLI memory-maps both arrays, optimizes the model's original training objective with AdamW, and saves the updated model and configuration together. The saved inference bundle contains the updated weights and architecture. To resume an optimizer mid-run, persist its state in your own training loop. Load the result with `RaForgePipeline.from_pretrained("runs/kradar-tuned")`.

To supply your own dataset, use a PyTorch DataLoader that yields `(lidar_window, measured_target)` pairs with the same shapes. The engine accepts a reusable loader, handles batching masks on the model device, and returns sample-weighted loss.

```python
from raforge import RaForgePipeline
from raforge.training import TrainingConfig, train

pipe = RaForgePipeline.from_pretrained("hub/kradar").to(device)
history = train(pipe, loader, TrainingConfig(max_steps=100, learning_rate=1e-5))
pipe.save_pretrained("runs/kradar-tuned")
```

For a new radar that shares the model grid and valid range, add `--output-sensor my-radar` to the CLI and save to `runs/my-radar`. The resulting bundle can be selected with `RaForgePipeline.from_pretrained("runs", sensor="my-radar")`.

In an existing training loop, use the low-level API. With normalized tensors on the model device and a Boolean mask of shape `(B, T, H, W)`, one update uses the model loss.

```python
model = pipe.model.train()
optimizer.zero_grad(set_to_none=True)
loss, components = model.compute_loss(lidar, None, target, valid_range_mask=valid)
loss.backward()
optimizer.step()
```

## Evaluate a scene

Run once per scene. The NumPy arrays must contain the same examples in the same order. Predictions and measured targets have shape `(N,H,W)`. LiDAR support may be the last occupancy grid `(N,H,W)` or the full chronological window `(N,T,H,W)`.

```sh
raforge evaluate --predictions radar.npy --targets measured.npy --lidar lidar.npy --batch-size 8
```

The command memory-maps the arrays, streams batches, and prints a JSON object with `frames`, `peaks`, `d_rp`, and `s_l`. The Python evaluator applies the same reduction to an existing evaluation loader.

```python
from raforge.evaluation import SceneEvaluator

scene = SceneEvaluator(invalid_rows=6)
for prediction, measured, lidar in scene_loader:
    scene.update(prediction, measured, lidar)
scores = scene.compute()
```

- **Response-profile distance** ($D_{RP}$, lower is better) measures the shape of range and azimuth profiles at eligible measured-radar peaks. Each profile spans 31 bins, with local alignment to allow small shifts. Across batches, sum the errors and divide by the total eligible peak count. A scene with zero eligible peaks has undefined $D_{RP}$.
- **LiDAR-conditioned local similarity** ($S_L$, higher is better) averages local SSIM scores around occupied cells in the last LiDAR frame. Across batches, average over frames. The score requires at least one valid occupied cell per frame.

## Extend the model

Start a new training run from a released architecture with fresh weights, or pass a trained model to the same pipeline. The sensor identifier travels with the model when saved.

```python
from raforge import RaForgePipeline
from raforge.io import inspect_bundle
from raforge.model import RaForgeModel

config = inspect_bundle("hub/kradar")
model = RaForgeModel.from_config(config.model)
# Train the model on the new sensor, then save it under its own name.
pipe = RaForgePipeline(model, sensor="my-radar")
pipe.save_pretrained("runs/my-radar")
```

The model configuration specifies the temporal encoder, spatial controls, response kernels and diffusion schedule. To export a compatible Lightning training checkpoint with an embedded RaForge training configuration, run the converter from an installed checkout:

```sh
raforge export training.ckpt runs/exported-sensor
```

For local distribution, keep the [model card](../hub/README.md) and a separate sensor directory per calibrated model. The contents of `hub/` form the root of a Hugging Face model repository. Large tensor files are excluded from the source repository by its `.gitignore`.
