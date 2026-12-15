"""Sensor manifests, checkpoint integrity and atomic bundle publication."""

import json
import os
import subprocess
import sys

import pytest
import torch
from safetensors.torch import save_file

from raforge.io import BundleConfig, inspect_bundle, load_bundle, save_bundle


def write_manifest(directory, **overrides):
    directory.mkdir(exist_ok=True)
    manifest = {"format_version": 1, "sensor": "test", "model": {}, **overrides}
    (directory / "config.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_inspect_without_weights_or_ml_runtime(tmp_path):
    write_manifest(tmp_path)
    manifest = inspect_bundle(tmp_path)
    assert manifest.to_dict() == {"format_version": 1, "sensor": "test", "model": {}}
    with pytest.raises(ValueError, match="No weights_sha256"):
        inspect_bundle(tmp_path, verify_weights=True)
    # Use the same Python and package location as the running test process.
    from pathlib import Path

    import raforge

    package_root = Path(raforge.__file__).resolve().parents[1]
    subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            "from raforge.io import inspect_bundle; import sys; "
            "assert inspect_bundle(sys.argv[1]).sensor == 'test'; "
            "assert {'torch', 'diffusers', 'huggingface_hub'}.isdisjoint(sys.modules)",
            str(tmp_path),
        ],
        check=True,
        env={**os.environ, "PYTHONPATH": str(package_root)},
    )


def test_hub_config_only_and_legacy_manifest(tmp_path, monkeypatch):
    write_manifest(tmp_path / "test")
    fetched = []

    def snapshot(**kwargs):
        fetched.append(kwargs)
        return str(tmp_path)

    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot)
    assert inspect_bundle("owner/repo", sensor="test", revision="tag").sensor == "test"
    assert fetched[0]["allow_patterns"] == ["test/config.json"]
    assert fetched[0]["revision"] == "tag"
    with pytest.raises(FileNotFoundError):
        load_bundle(tmp_path, sensor="test")
    write_manifest(tmp_path / "test", sensor="different")
    with pytest.raises(ValueError, match="identifies as"):
        inspect_bundle(tmp_path, sensor="test")


@pytest.mark.parametrize(
    "overrides",
    [
        {"format_version": True},
        {"format_version": 2},
        {"sensor": "../test"},
        {"weights_sha256": "broken"},
        {"model": []},
    ],
)
def test_reject_ambiguous_or_malformed_manifests(overrides):
    fields = {"sensor": "test", "model": {}, **overrides}
    with pytest.raises(ValueError):
        BundleConfig(**fields)


def test_strict_state_legacy_load_and_conflicting_aliases(tmp_path, tiny_model):
    save_bundle(tiny_model, tmp_path, sensor="test")
    config_path = tmp_path / "config.json"
    config = json.loads(config_path.read_text())
    del config["weights_sha256"]
    config_path.write_text(json.dumps(config))
    loaded, manifest = load_bundle(tmp_path)
    assert manifest.weights_sha256 is None
    assert not loaded.training

    state = {name: tensor.clone() for name, tensor in tiny_model.state_dict().items()}
    first_names = {}
    for name, tensor in tiny_model.state_dict(keep_vars=True).items():
        original = first_names.setdefault(id(tensor), name)
        if original != name:
            state[name] = state[name] + 1
            break
    else:
        pytest.fail("Expected shared radar response parameters")
    save_file(state, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="Conflicting values"):
        load_bundle(tmp_path)
    del state[name]
    save_file(state, str(tmp_path / "model.safetensors"))
    with pytest.raises(RuntimeError, match="Missing key"):
        load_bundle(tmp_path)


def test_interrupted_save_preserves_empty_destination(
    tmp_path, tiny_model, monkeypatch
):
    dest = tmp_path / "target"
    dest.mkdir()

    def fail_after_serialization(*args, **kwargs):
        raise OSError("failed verification read")

    monkeypatch.setattr("raforge.io.bundles._sha256", fail_after_serialization)
    with pytest.raises(OSError, match="verification"):
        save_bundle(tiny_model, dest, sensor="test")
    assert list(dest.iterdir()) == []
    assert list(tmp_path.iterdir()) == [dest]


def test_extend_architecture_with_local_model_class(tmp_path, tiny_model):
    from raforge import RaForgeModel
    from raforge.inference import RaForgePipeline

    class LocalSensorModel(RaForgeModel):
        """An application-defined variant with one extra calibrated response gain."""

        def __init__(self, gain=1.0, **kwargs):
            super().__init__(**kwargs)
            self.response_gain = torch.nn.Parameter(torch.tensor(float(gain)))
            self.register_to_config(gain=gain)

    arguments = {
        key: value
        for key, value in tiny_model.config.items()
        if not key.startswith("_")
    }
    model = LocalSensorModel(**arguments, gain=0.75)
    bundle = save_bundle(model, tmp_path, sensor="extension")
    pipe = RaForgePipeline.from_pretrained(tmp_path, model_class=LocalSensorModel)
    assert bundle == inspect_bundle(tmp_path, verify_weights=True)
    assert bundle.model["gain"] == 0.75
    assert isinstance(pipe.model, LocalSensorModel)
    assert pipe.model.response_gain.item() == 0.75
