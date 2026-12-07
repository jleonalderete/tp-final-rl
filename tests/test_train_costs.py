"""Tests for TD3 in the transaction-cost training command."""

import csv
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from tp_final_rl.env import MONTHLY_TEN_YEARS
from tp_final_rl.train import (
    _build_sac,
    _build_td3,
    _fraction_points_to_action,
    _GaussianActionNoise,
    _training_env,
)

_CONFIG = replace(MONTHLY_TEN_YEARS, cost=0.005, random_initial_fraction=True)


def test_fraction_points_move_the_monthly_target_by_the_same_points() -> None:
    env = _training_env(_CONFIG)
    shift = _fraction_points_to_action(10, _CONFIG.max_risky_fraction)
    targets = []
    for action in (-0.5, -0.5 + shift):
        env.reset(seed=11)
        _, _, _, _, info = env.step(np.array([action]))
        targets.append(info["target_fraction"])
    assert targets[1] - targets[0] == pytest.approx(0.10)
    env.close()


def test_td3_noise_is_converted_from_fraction_points(tmp_path: Path) -> None:
    env = _training_env(_CONFIG)
    model = _build_td3(env, 11, tmp_path, max_risky_fraction=_CONFIG.max_risky_fraction)
    noise = model.action_noise
    assert isinstance(noise, _GaussianActionNoise)
    assert noise.std == pytest.approx(0.10)
    assert model.target_policy_noise == pytest.approx(0.02)
    assert model.target_noise_clip == pytest.approx(0.05)
    assert model.policy_delay == 2
    env.close()


def test_td3_matches_sac_on_shared_settings(tmp_path: Path) -> None:
    env = _training_env(_CONFIG)
    td3 = _build_td3(env, 11, tmp_path, max_risky_fraction=_CONFIG.max_risky_fraction)
    sac = _build_sac(env, 11, tmp_path, hide_actor_time=False)
    for name in (
        "gamma",
        "batch_size",
        "learning_starts",
        "learning_rate",
        "tau",
        "buffer_size",
        "train_freq",
        "gradient_steps",
    ):
        assert getattr(td3, name) == getattr(sac, name), name
    assert td3.policy_kwargs["net_arch"] == sac.policy_kwargs["net_arch"] == [32, 32]
    for model in (td3, sac):
        vec_env = model.get_env()
        assert vec_env is not None
        vec_env.seed(11)
        vec_env.reset()
        _, scaled, _, infos = vec_env.step(np.array([[0.0]]))
        raw = np.log(infos[0]["wealth"] / _CONFIG.initial_wealth)
        assert scaled[0] == pytest.approx(1_000 * raw, rel=1e-6)
    env.close()


def test_initial_td3_actor_and_target_choose_half_risky(tmp_path: Path) -> None:
    env = _training_env(_CONFIG)
    model = _build_td3(env, 11, tmp_path, max_risky_fraction=_CONFIG.max_risky_fraction)
    observations = np.array([[0.0, 1.0], [0.5, 0.5], [1.7, 0.01]], dtype=np.float32)
    actions, _ = model.predict(observations, deterministic=True)
    targets = (actions[:, 0] + 1) * (_CONFIG.max_risky_fraction / 2)
    np.testing.assert_allclose(targets, 0.5, atol=1e-6)
    with torch.no_grad():
        target_actions = model.actor_target(torch.as_tensor(observations)).numpy()
    np.testing.assert_allclose(target_actions, -0.5, atol=1e-6)
    env.close()


def test_td3_exploration_noise_is_seeded() -> None:
    first = _GaussianActionNoise(0.1, np.random.default_rng(3))
    second = _GaussianActionNoise(0.1, np.random.default_rng(3))
    draws = np.array([first() for _ in range(2_000)])
    np.testing.assert_array_equal(draws, [second() for _ in range(2_000)])
    assert draws.std() == pytest.approx(0.1, rel=0.05)


def test_cost_cli_trains_td3_without_costs(tmp_path: Path) -> None:
    directory = tmp_path / "td3"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "tp_final_rl.train_costs",
            "--algorithm",
            "td3",
            "--cost",
            "0",
            "--seed",
            "11",
            "--steps",
            "1200",
            "--eval-every",
            "600",
            "--eval-episodes",
            "2",
            "--output-dir",
            str(directory),
        ],
        check=True,
    )
    settings = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    assert settings["algorithm"] == "td3"
    assert settings["environment"]["cost"] == 0
    assert settings["reward_scale"] == 1_000
    assert settings["target_noise_std_pp"] == 2
    with (directory / "test.csv").open(encoding="utf-8", newline="") as stream:
        (row,) = list(csv.DictReader(stream))
    assert int(row["episodes"]) == 512
    assert float(row["td3_fees"]) == 0
    assert (directory / "model.zip").exists()
