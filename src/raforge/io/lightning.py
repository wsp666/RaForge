"""Conversion of existing Lightning checkpoints to the public sensor bundle format."""

from __future__ import annotations

from pathlib import Path
from zipfile import is_zipfile

from .bundles import _restore_state, _write_bundle
from .config import BundleConfig, validate_sensor


def export_lightning_checkpoint(
    checkpoint: str | Path, directory: str | Path
) -> BundleConfig:
    """Export model tensors and architecture, excluding training and optimizer state."""
    import torch

    from ..model import build_model

    checkpoint = Path(checkpoint)
    data = torch.load(
        checkpoint, map_location="cpu", weights_only=True, mmap=is_zipfile(checkpoint)
    )
    try:
        config = data["hyper_parameters"]["config"]
        model_name = config["model"]["name"]
        sensor = validate_sensor(config["data"]["dataset_type"])
        state = {
            key.removeprefix("model."): value
            for key, value in data["state_dict"].items()
            if key.startswith("model.")
        }
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(
            "Expected a Lightning checkpoint with an embedded RaForge config and model state"
        ) from exc
    if model_name not in {"ddiff", "raforge"}:
        raise ValueError(f"Expected a RaForge Lightning model, got {model_name!r}")
    model = build_model(config)
    _restore_state(model, state)
    architecture = dict(model.config)
    del model, data
    # Save the source tensors directly to preserve their checkpoint precision.
    return _write_bundle(
        directory, sensor=sensor, model_config=architecture, state=state
    )
