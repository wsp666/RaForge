import json
from dataclasses import replace

import pytest

from raforge.recipes import list_recipes, load_recipe


@pytest.mark.parametrize("sensor", ["kradar", "radelft"])
def test_sensor_recipe_defaults(sensor):
    recipe = load_recipe(sensor)
    settings = recipe.training
    assert sensor in list_recipes()
    assert (settings.warmup_steps, settings.learning_rate, settings.min_lr) == (
        1000,
        1e-4,
        1e-6,
    )
    model = recipe.model_config
    assert (model["range_kernel_size"], model["azimuth_kernel_size"]) == (31, 31)
    assert (model["range_width"], model["azimuth_width"], model["exponent"]) == (
        6,
        3,
        2,
    )
    assert (model["range_decay"], model["azimuth_decay"]) == pytest.approx(
        (0.15599898993968964, 0.1861487776041031)
    )
    assert (model["num_train_timesteps"], model["num_inference_steps"]) == (100, 16)


def test_standalone_json_and_independent_instances(tmp_path):
    original = load_recipe("kradar")
    config = original.to_dict()
    config["sensor"] = "new-radar"
    config["model"]["range_width"] = 8
    assert {"world_size", "save_top_k", "save_last"}.isdisjoint(config["training"])
    assert "reference_run" not in config
    path = tmp_path / "custom.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    assert load_recipe(path).to_dict() == config
    assert load_recipe(str(path)).to_dict() == config
    assert original.model_config["range_width"] == 6
    assert load_recipe("kradar").model_config["range_width"] == 6


def test_recipe_initializes_fresh_model(tmp_path, monkeypatch):
    import torch

    recipe = load_recipe("radelft")
    small = dict(
        recipe.model_config,
        sample_size=[32, 32],
        base_channels=8,
        condition_dim=16,
        spatial_embed_dims=[8, 16, 24],
        spatial_num_heads=[2, 4, 6],
        block_out_channels=[8, 16],
        layers_per_block=1,
        spatial_pyramid_channels=[8, 16],
        reflector_hidden_channels=8,
        spatial_projected_input_channels=8,
    )
    custom = replace(recipe, model_config=small)
    monkeypatch.chdir(tmp_path)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4)
        model = custom.build_model()
    assert tuple(model.config.sample_size) == (32, 32)
    assert model.global_response.range_width().item() == pytest.approx(6.0)
    assert model.global_response.azimuth_width().item() == pytest.approx(3.0)
    assert model.control_builder.response is model.directional_noise.response
    assert model.config.ra_motion_mode == "no_flow"


def test_invalid_recipe_reports_field(tmp_path):
    config = load_recipe("kradar").to_dict()
    config["training"]["warmup_steps"] = -1
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="warmup_steps"):
        load_recipe(path)
    with pytest.raises(ValueError, match="Unknown training recipe"):
        load_recipe("unknown-radar")
