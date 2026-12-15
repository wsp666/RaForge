"""Load installed sensor recipes or a local JSON recipe."""

from __future__ import annotations

import json
from importlib.resources import files
from pathlib import Path

from .config import TrainingRecipe


def list_recipes() -> tuple[str, ...]:
    """Return the sensor keys shipped in this installation."""
    entries = files(__package__).joinpath("presets").iterdir()
    return tuple(
        sorted(entry.name[:-5] for entry in entries if entry.name.endswith(".json"))
    )


def load_recipe(source: str | Path) -> TrainingRecipe:
    """Read a built-in sensor key or a local recipe file, independently of model weights."""
    if isinstance(source, Path) or Path(source).suffix.lower() == ".json":
        path = Path(source).expanduser()
        return TrainingRecipe.from_dict(json.loads(path.read_text(encoding="utf-8")))
    names = list_recipes()
    if source not in names:
        raise ValueError(
            f"Unknown training recipe {source!r}. Available recipes: {', '.join(names)}"
        )
    resource = files(__package__).joinpath("presets").joinpath(f"{source}.json")
    recipe = TrainingRecipe.from_dict(json.loads(resource.read_text(encoding="utf-8")))
    if recipe.sensor != source:
        raise ValueError(
            f"Installed recipe {source!r} declares sensor {recipe.sensor!r}"
        )
    return recipe
