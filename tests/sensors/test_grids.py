import pytest
import torch

from raforge.preprocessing import prepare_ra_grid


@pytest.mark.parametrize("sensor", ["kradar", "radelft"])
def test_native_grid_and_per_frame_scaling(sensor):
    grid = torch.zeros(2, 256, 256)
    grid[:, 0, 0] = 30000
    grid[0, 80:82, 90:92] = 20
    grid[1, 80:82, 90:92] = 4
    result = prepare_ra_grid(grid, sensor=sensor)
    assert result.shape == (2, 128, 128)
    assert result[:, :6].count_nonzero() == 0
    row, col = (80, 90) if sensor == "kradar" else (40, 45)
    assert torch.all(result[:, row, col] == 1)
    assert torch.equal(result[0], result[1])
    assert not prepare_ra_grid(torch.ones(128, 128), sensor=sensor).any()


def test_custom_profile_from_file_and_built_in_metadata(tmp_path):
    import json

    from raforge.sensors import SensorProfile, get_sensor_profile, list_sensor_profiles

    assert list_sensor_profiles() == ("kradar", "radelft")
    assert get_sensor_profile("radelft").radar == "Texas Instruments MMWCAS-RF-EVM"
    path = tmp_path / "profile.json"
    path.write_text(
        json.dumps(
            {
                "sensor": "custom",
                "radar": "Test receiver",
                "grid_size": [24, 32],
                "resampling": "crop",
                "invalid_range_rows": 3,
            }
        )
    )
    profile = SensorProfile.from_file(path)
    x = torch.zeros(2, 26, 35)
    x[:, :3] = 5
    x[:, 4, 5] = 1
    result = prepare_ra_grid(x, sensor=profile)
    assert result.shape == (2, 24, 32)
    assert result[:, :3].count_nonzero() == 0
    assert (result[:, 4, 5] == 1).all()
    with pytest.raises(ValueError, match="valid range"):
        SensorProfile("custom", "test", (24, 32), "area", 24)


def test_shipped_profiles_match_bundle_geometry():
    from dataclasses import replace
    from pathlib import Path

    from raforge.io import inspect_bundle
    from raforge.sensors import get_sensor_profile, list_sensor_profiles

    hub = Path(__file__).resolve().parents[2] / "hub"
    for key in list_sensor_profiles():
        config = inspect_bundle(hub, sensor=key)
        profile = get_sensor_profile(key)
        profile.validate_bundle(config)
        with pytest.raises(ValueError, match="sensor"):
            replace(profile, sensor="other").validate_bundle(config)
        with pytest.raises(ValueError, match="grid"):
            replace(profile, grid_size=(96, 128)).validate_bundle(config)


@pytest.mark.parametrize("sensor", ["kradar", "radelft"])
def test_near_range_boundary(sensor):
    grid = torch.zeros(128, 128)
    grid[5:7, 64] = 1
    result = prepare_ra_grid(grid, sensor=sensor)
    assert result[5, 64] == 0
    assert result[6, 64] == 1
