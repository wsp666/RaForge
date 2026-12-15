# Architecture and public APIs

A sensor profile defines the grid shape, resampling rule and valid range used in preprocessing. A model bundle describes the trained architecture and its parameters. The model itself accepts tensors, so a dataset, simulator or service can implement its own acquisition adapter and use the same checkpoint.

## Package layout

```text
src/raforge/
├── recipes/         Weight-free sensor architectures and scratch training settings
├── sensors/         Native grids, JSON acquisition presets, normalization
├── model/           RaForgeModel, construction and the training objective
│   ├── encoders/    Per-frame LiDAR features and temporal fusion
│   ├── priors/      Reflector amplitudes, response kernels and shaped noise
│   └── diffusion/   Velocity denoiser, spatial controls and scheduler
├── io/              Bundle manifests, local/Hub resolution and serialization
├── inference/       Prepared batches, masks and the sampling pipeline
├── training/        Paired arrays, scratch training, fine-tuning and distributed execution
├── evaluation/      Per-frame metrics and per-scene accumulation
└── cli/             Argument parsing, array files and command dispatch
```

The model has no file or Hub dependencies. The pipeline uses `io` to load its model and delegates the actual sampling to `RaForgeModel.sample`. Training and inference share the same shape and mask checks. The CLI calls the same public functions available to Python users.

| Task | Public interface | Result |
| --- | --- | --- |
| Prepare a sensor grid | `raforge.sensors.prepare_ra_grid` | Float tensor on the profile's grid, normalized per frame |
| Inspect a checkpoint | `raforge.io.inspect_bundle` | A `BundleConfig` with model settings, sensor ID and optional weight hash |
| Synthesize a spectrum | `raforge.RaForgePipeline` | A batch of last-frame RA intensity maps |
| Inspect intermediate maps | `pipeline.model.sample` | A dictionary including the sparse reflector map, response prior and sampled intensity |
| Train from scratch | `raforge.recipes.load_recipe`, `raforge.training.train_from_scratch` | A new sensor pipeline and its training history |
| Resume scratch training | `raforge train --resume`, `train_from_scratch(..., resume_from=...)` | The selected sensor pipeline and the accumulated history |
| Fine-tune on paired tensors | `raforge.training.train` | In-place model updates and loss history |
| Evaluate one scene | `raforge.evaluation.SceneEvaluator` | Response-profile distance, local similarity and their denominators |
| Save or convert a model | `raforge.io.save_bundle`, `export_lightning_checkpoint` | A directory that loads through `from_pretrained` |

The existing imports from `raforge.pipeline`, `raforge.preprocessing` and `raforge.metrics` remain available. Use the package names above in new integrations.

## Add a radar acquisition profile

The built-in grid profiles are plain JSON. A custom adapter can supply the same fields in a local file. The following example describes an acquisition already registered in polar coordinates, with a rectangular working grid and eight invalid near-range bins.

```json
{
  "sensor": "my-radar",
  "radar": "Custom receiver",
  "grid_size": [96, 128],
  "resampling": "area",
  "invalid_range_rows": 8
}
```

`crop` keeps the leading range and azimuth bins. `area` downsamples the complete native field of view. Register coordinates and order azimuth bins before applying the profile.

```sh
raforge prepare --profile my-radar.json --input native.npy --output aligned.npy
```

Before pairing a custom profile with its trained weights, check the sensor identifier, model grid and masked range extent. For a rectangular model, construct and train the architecture for the intended dimensions. Use dimensions divisible by 16 for the default four-bin patch embedding and two patch-merging stages.

```python
from raforge.io import inspect_bundle
from raforge.sensors import SensorProfile, prepare_ra_grid

profile = SensorProfile.from_file("my-radar.json")
profile.validate_bundle(inspect_bundle("models/my-radar"))
lidar = prepare_ra_grid(native_window, sensor=profile)
```

## Work on the model or the package

For changes to echo formation, start in `model/priors/`. The same response parameters shape both the lifted echo prior and directional noise. Keep shared parameter identities and state-dict keys compatible when editing these modules. Changes to the reverse trajectory belong in `model/diffusion/`; changes to spatial or temporal LiDAR features belong in `model/encoders/`.

For a model subclass with a different denoiser or extra configuration fields, pass your Python class explicitly with `RaForgePipeline.from_pretrained(path, model_class=MyRaForgeModel)`. Its constructor must accept the saved configuration and its parameters must match the saved state. The model class is selected by the calling application.

Install development dependencies with `python -m pip install -e '.[dev]'`. Run `ruff check .`, `ruff format --check .`, `python -m pytest` and `python -m build` from the project root. The CPU tests construct small real models and run without downloading weights. The CI workflow builds and installs the wheel so these checks also exercise packaged sensor profiles.
