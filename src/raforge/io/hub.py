"""Resolve local directories and Hugging Face snapshots using the same bundle layout."""

from pathlib import Path

from .config import validate_sensor

CONFIG_NAME = "config.json"
WEIGHTS_NAME = "model.safetensors"


def resolve_directory(
    source: str | Path,
    *,
    sensor: str | None,
    revision: str | None,
    local_files_only: bool,
    token: str | bool | None,
    include_weights: bool,
) -> Path:
    path = Path(source).expanduser()
    subfolder = Path(validate_sensor(sensor)) if sensor is not None else Path()
    if path.is_dir():
        return path / subfolder
    if (
        isinstance(source, Path)
        or path.exists()
        or str(source).startswith((".", "/", "~"))
    ):
        raise FileNotFoundError(f"Expected a local model directory at {path}")

    from huggingface_hub import snapshot_download

    filenames = (CONFIG_NAME, WEIGHTS_NAME) if include_weights else (CONFIG_NAME,)
    snapshot = snapshot_download(
        repo_id=source,
        allow_patterns=[(subfolder / filename).as_posix() for filename in filenames],
        revision=revision,
        local_files_only=local_files_only,
        token=token,
    )
    return Path(snapshot) / subfolder
