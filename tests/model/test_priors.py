import pytest
import torch

from raforge.model.priors import (
    DirectionalNoise,
    GlobalSincResponse,
    SincControlBuilder,
)


def make_response():
    return GlobalSincResponse(7, 5, 3.0, 2.5, 0.08, 0.1)


def test_impulse_and_noise_use_the_same_directional_response():
    response = make_response()
    builder = SincControlBuilder(response)
    noise = DirectionalNoise(response)
    assert builder.response is noise.response
    peaks = torch.zeros(1, 1, 17, 13)
    peaks[..., 8, 6] = 1
    outputs = builder(peaks)
    expected_range = response.range_control_kernel.detach().clone()
    expected_range[3] = 0
    expected_azimuth = response.azimuth_control_kernel.detach().clone()
    expected_azimuth[2] = 0
    torch.testing.assert_close(
        outputs["range_sidelobes"][0, 0, 5:12, 6], expected_range
    )
    torch.testing.assert_close(
        outputs["azimuth_sidelobes"][0, 0, 8, 4:9], expected_azimuth
    )
    assert outputs["sinc_control"][0, 0, 8, 6] > outputs["sinc_control"][0, 0, 0, 0]
    torch.testing.assert_close(noise.range_noise_kernel.norm(), torch.tensor(1.0))
    torch.testing.assert_close(noise.azimuth_noise_kernel.norm(), torch.tensor(1.0))
    torch.testing.assert_close(noise.energy_proportions().sum(), torch.tensor(1.0))


def test_reflect_padding_reports_insufficient_axis_length():
    builder = SincControlBuilder(make_response())
    with pytest.raises(ValueError, match="range response radius"):
        builder(torch.zeros(1, 1, 3, 13))


@pytest.mark.parametrize(
    "energies,white_floor", [((0.1, -0.2, 1.1), 0.15), ((0.4, 0.4, 0.2), 1.0)]
)
def test_directional_noise_rejects_invalid_energy_budgets(energies, white_floor):
    with pytest.raises(ValueError, match="energy"):
        DirectionalNoise(make_response(), energies, white_floor)
