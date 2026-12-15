"""LiDAR-conditioned radar spectrum synthesis."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .inference import RaForgePipeline
    from .model import RaForgeModel

__all__ = ["RaForgeModel", "RaForgePipeline"]


def __getattr__(name: str):
    # Metadata inspection and CLI help can run before importing the model runtime.
    if name == "RaForgeModel":
        from .model import RaForgeModel

        return RaForgeModel
    if name == "RaForgePipeline":
        from .inference import RaForgePipeline

        return RaForgePipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
