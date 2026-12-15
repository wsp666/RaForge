"""LiDAR-conditioned, sensor-specific radar generation."""

from __future__ import annotations

from pathlib import Path

import torch

from ..io import load_bundle, save_bundle
from ..io.config import validate_sensor
from ..model import RaForgeModel
from .inputs import Array, prepare_inputs


class RaForgePipeline:
    """Generate normalized last-frame radar spectra on a sensor's range–azimuth grid.

    Construct from a RaForgeModel to use a custom architecture, or load a
    sensor bundle with from_pretrained(). The underlying PyTorch module is
    accessible as `model` for training or inspecting intermediate predictions.
    """

    def __init__(self, model: RaForgeModel, sensor: str):
        self.model = model.eval()
        self.sensor = validate_sensor(sensor)

    @classmethod
    def from_pretrained(
        cls,
        source: str | Path,
        *,
        sensor: str | None = None,
        revision: str | None = None,
        local_files_only: bool = False,
        token: str | bool | None = None,
        model_class: type[RaForgeModel] | None = None,
    ) -> RaForgePipeline:
        """Load a local directory or Hub repo ID, optionally selecting a sensor subfolder.

        Pass a pathlib.Path for an explicitly local directory. Hub downloads
        resolve config and weights at the same revision. Both local and remote
        bundles are checksum-verified when a digest is provided. Supply a local
        model_class for a bundle trained with an extended RaForge architecture.
        """
        model, config = load_bundle(
            source,
            sensor=sensor,
            revision=revision,
            local_files_only=local_files_only,
            token=token,
            model_class=model_class,
        )
        return cls(model, sensor=config.sensor)

    def save_pretrained(self, directory: str | Path) -> None:
        """Write a complete sensor bundle into a new or empty local directory."""
        save_bundle(self.model, directory, sensor=self.sensor)

    def to(self, device: torch.device | str) -> RaForgePipeline:
        """Move the model to a PyTorch device and return this pipeline."""
        self.model.to(device=device)
        return self

    @torch.inference_mode()
    def __call__(
        self,
        lidar: Array,
        *,
        valid_range_mask: Array | None = None,
        lidar_flow: Array | None = None,
        num_inference_steps: int | None = None,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Predict (B,H,W) intensities from aligned, frame-normalized LiDAR in [0,1].

        lidar accepts a window (T,H,W) or batch (B,T,H,W). A boolean mask can
        be shared (H,W), per batch item (B,H,W), or per frame (B,T,H,W). For
        a single window, (T,H,W) masks also work. Excluded cells are zero in
        the prediction. External-flow models take flow in (B,T-1,2,H,W) grid
        units. The released sensor models use LiDAR alone.

        A seed reproduces the same batch on the same device and backend. A
        generator on the model device produces successive draws across calls.
        """
        parameter = next(self.model.parameters())
        config = self.model.config
        inputs = prepare_inputs(
            lidar,
            window_size=config.window_size,
            sample_size=config.sample_size,
            invalid_range_rows=config.invalid_range_rows,
            valid_range_mask=valid_range_mask,
            lidar_flow=lidar_flow,
            device=parameter.device,
            dtype=parameter.dtype,
        )
        output = self.model.sample(
            inputs.lidar,
            lidar_flow=inputs.lidar_flow,
            valid_range_mask=inputs.valid_range_mask,
            num_inference_steps=num_inference_steps,
            seed=seed,
            generator=generator,
        )
        return output["ra_intensity"].masked_fill(~inputs.valid_range_mask[:, -1], 0)
