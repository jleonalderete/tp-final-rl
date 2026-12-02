"""Tests for the PPO environment adapter and training entry point."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from stable_baselines3 import PPO

from tp_final_rl.env import PortfolioConfig
from tp_final_rl.train import _build_ppo, _training_env


def test_training_action_range_maps_to_portfolio_fractions() -> None:
    env = _training_env(PortfolioConfig(horizon=1))
    for normalized, target in [(-1.0, 0.0), (-0.5, 0.25), (0.0, 0.5), (1.0, 1.0)]:
        env.reset(seed=11)
        _, _, terminated, truncated, info = env.step(np.array([normalized]))
        assert info["target_fraction"] == pytest.approx(target)
        assert terminated
        assert not truncated
    env.close()


def test_initial_ppo_targets_a_quarter_across_observations() -> None:
    env = _training_env(PortfolioConfig())
    model = _build_ppo(env, seed=11)
    observations = np.array([[0.0, 1.0], [0.35, 0.82], [0.9, 0.1]])
    actions, _ = model.predict(observations, deterministic=True)
    np.testing.assert_array_equal(actions, np.full((3, 1), -0.5))
    env.close()


def test_training_cli_saves_a_loadable_model(tmp_path: Path) -> None:
    directory = tmp_path / "training"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "tp_final_rl.train",
            "--seeds",
            "11",
            "--steps",
            "1000",
            "--output-dir",
            str(directory),
        ],
        check=True,
    )
    settings = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    assert settings["seeds"] == [11]
    assert settings["steps"] == 1000
    assert settings["environment"]["horizon"] == 365
    seed_directory = directory / "seed_11"
    assert list((seed_directory / "tensorboard").rglob("events.out.tfevents.*"))

    model = PPO.load(seed_directory / "model.zip", device="cpu")
    assert model.num_timesteps == 1000
    assert model.gamma == 1.0
    action, _ = model.predict(np.array([0.0, 1.0]), deterministic=True)
    assert model.action_space.contains(action)
    assert float(action[0]) != pytest.approx(-0.5, abs=1e-5)
