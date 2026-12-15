"""Inspect, load and atomically save local or Hub-hosted sensor bundles."""

from __future__ import annotations

import hashlib
import json
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .config import BundleConfig
from .hub import CONFIG_NAME, WEIGHTS_NAME, resolve_directory

if TYPE_CHECKING:
    import torch

    from ..model import RaForgeModel


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_manifest(directory: Path, sensor: str | None) -> BundleConfig:
    manifest = BundleConfig.read(directory / CONFIG_NAME)
    if sensor is not None and sensor != manifest.sensor:
        raise ValueError(
            f"Selected sensor {sensor!r}, but bundle identifies as {manifest.sensor!r}"
        )
    return manifest


def _verify_digest(weights: Path, manifest: BundleConfig) -> None:
    if manifest.weights_sha256 is None:
        raise ValueError(f"No weights_sha256 is available for {weights.parent}")
    if _sha256(weights) != manifest.weights_sha256:
        raise ValueError(f"Weight checksum mismatch in {weights.parent}")


def inspect_bundle(
    source: str | Path,
    *,
    sensor: str | None = None,
    revision: str | None = None,
    local_files_only: bool = False,
    token: str | bool | None = None,
    verify_weights: bool = False,
) -> BundleConfig:
    """Read metadata without building a model. Request verify_weights to check SHA-256.

    A Hub inspection fetches only the config by default. A digest check requires
    both the weights and a digest recorded in the manifest.
    """
    directory = resolve_directory(
        source,
        sensor=sensor,
        revision=revision,
        local_files_only=local_files_only,
        token=token,
        include_weights=verify_weights,
    )
    manifest = _read_manifest(directory, sensor)
    if verify_weights:
        _verify_digest(directory / WEIGHTS_NAME, manifest)
    return manifest


def load_bundle(
    source: str | Path,
    *,
    sensor: str | None = None,
    revision: str | None = None,
    local_files_only: bool = False,
    token: str | bool | None = None,
    model_class: type[RaForgeModel] | None = None,
) -> tuple[RaForgeModel, BundleConfig]:
    """Load an evaluation-mode CPU model and its manifest from a single snapshot.

    Version 1 bundles with a digest are checked before deserialization. Earlier
    version 1 bundles can omit the digest. All models require a strict state load.
    Pass a local RaForgeModel subclass to restore a custom architecture.
    """
    directory = resolve_directory(
        source,
        sensor=sensor,
        revision=revision,
        local_files_only=local_files_only,
        token=token,
        include_weights=True,
    )
    manifest = _read_manifest(directory, sensor)
    weights = directory / WEIGHTS_NAME
    if manifest.weights_sha256 is not None:
        _verify_digest(weights, manifest)
    from safetensors.torch import load_file

    if model_class is None:
        from ..model import RaForgeModel

        model_class = RaForgeModel

    state = load_file(str(weights), device="cpu")
    model = model_class(**manifest.model)
    _restore_state(model, state)
    return model.eval(), manifest


def _restore_state(model: RaForgeModel, state: Mapping[str, torch.Tensor]) -> None:
    """Require a complete state and consistent values for tied response parameters."""
    import torch

    # load_state_dict validates keys and shapes, but successive keys targeting
    # one parameter would otherwise silently overwrite each other's values.
    first_name: dict[int, str] = {}
    for name, tensor in model.state_dict(keep_vars=True).items():
        original = first_name.setdefault(id(tensor), name)
        if name != original and name in state and original in state:
            first, alias = state[original], state[name]
            if first.dtype != alias.dtype or not torch.equal(first, alias):
                raise ValueError(
                    f"Conflicting values for shared model tensors {original!r} and {name!r}"
                )
    model.load_state_dict(state, strict=True)


def _write_bundle(
    directory: str | Path,
    *,
    sensor: str,
    model_config: Mapping[str, Any],
    state: Mapping[str, torch.Tensor],
) -> BundleConfig:
    """Stage, verify and publish the exact named tensors as one directory."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    base = BundleConfig(
        sensor=sensor,
        model={k: v for k, v in model_config.items() if not k.startswith("_")},
    )
    directory = Path(directory).expanduser()
    if (
        directory.is_symlink()
        or directory.exists()
        and (not directory.is_dir() or any(directory.iterdir()))
    ):
        raise FileExistsError(f"Choose a new or empty bundle directory: {directory}")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent) as temporary:
        staging = Path(temporary) / "bundle"
        staging.mkdir()
        weights = staging / WEIGHTS_NAME
        # Shared response parameters have independent entries in the saved state.
        # Keep each entry so a strict PyTorch loader can restore the original aliases.
        tensors = {
            name: value.detach().to(device="cpu", copy=True).contiguous()
            for name, value in state.items()
        }
        save_file(tensors, str(weights), metadata={"format": "pt"})
        with safe_open(weights, framework="pt", device="cpu") as saved:
            if set(saved.keys()) != set(tensors):
                raise ValueError("Serialized tensor names differ from the source state")
            for name, tensor in tensors.items():
                result = saved.get_tensor(name)
                if result.dtype != tensor.dtype or not torch.equal(result, tensor):
                    raise ValueError(
                        f"Serialized tensor differs from the source state: {name}"
                    )
        manifest = BundleConfig(
            sensor=base.sensor, model=base.model, weights_sha256=_sha256(weights)
        )
        config_file = staging / CONFIG_NAME
        config_file.write_text(
            json.dumps(manifest.to_dict(), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        # Constructor arguments can contain tuples. Return the same JSON types
        # callers will see when they next inspect the published bundle.
        manifest = BundleConfig.read(config_file)
        staging.rename(directory)
    return manifest


def save_bundle(
    model: RaForgeModel, directory: str | Path, *, sensor: str
) -> BundleConfig:
    """Write a complete bundle to a new or empty local directory and return its manifest."""
    return _write_bundle(
        directory, sensor=sensor, model_config=model.config, state=model.state_dict()
    )
