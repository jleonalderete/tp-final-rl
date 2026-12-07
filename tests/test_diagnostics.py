import csv
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import Logger

from tp_final_rl import diagnostics
from tp_final_rl.diagnostics import PairedUpdates, _expected_rewards, _shadow_update
from tp_final_rl.env import FloatArray, PortfolioConfig
from tp_final_rl.evaluate import _daily_reference, _merton_fraction
from tp_final_rl.train import _build_ppo, _training_env, main


def test_expected_reward_matches_executed_fraction() -> None:
    config = PortfolioConfig(horizon=1)
    raw = np.array([-2.0, -1.0, -0.5, 0.0, 1.0, 1.5])
    env = _training_env(config)
    targets = []
    for action in raw:
        env.reset(seed=42)
        targets.append(env.step(np.array([np.clip(action, -1, 1)]))[4]["target_fraction"])
    _, reference = _daily_reference(config, np.asarray(targets), _merton_fraction(config))
    np.testing.assert_array_equal(_expected_rewards(config, raw), reference)
    env.close()


def test_diagnostic_cli_requires_one_step(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    directory = tmp_path / "invalid"
    monkeypatch.setattr(
        sys, "argv", ["train", "--diagnose-updates", "--output-dir", str(directory)]
    )
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert not directory.exists()


def test_two_rollouts_preserve_ppo_and_replay_an_observed_update(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config = PortfolioConfig(horizon=1)
    control_states: list[dict[str, torch.Tensor]] = []

    def check_shadow(model: PPO, rewards: FloatArray) -> PPO:
        control = _shadow_update(model, model.rollout_buffer.rewards)
        control_states.append(control.policy.state_dict())
        return _shadow_update(model, rewards)

    monkeypatch.setattr(diagnostics, "_shadow_update", check_shadow)
    env = _training_env(config)
    model = _build_ppo(env, seed=11, rollout_steps=100)
    model.set_logger(Logger(None, []))
    model.learn(200, callback=PairedUpdates(config, tmp_path))
    env.close()

    # Compare both complete observed updates, including the second Adam step history.
    env = _training_env(config)
    plain = _build_ppo(env, seed=11, rollout_steps=100)
    plain.set_logger(Logger(None, []))
    for index, control_state in enumerate(control_states):
        plain.learn(100, reset_num_timesteps=index == 0)
        for name, value in plain.policy.state_dict().items():
            assert torch.equal(value, control_state[name])
    assert len(control_states) == 2
    for name, value in model.policy.state_dict().items():
        assert torch.equal(value, plain.policy.state_dict()[name])
    env.close()

    with (tmp_path / "updates.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row["steps"]) for row in rows] == [100, 200]
    assert float(rows[0]["target_pct"]) == pytest.approx(25)
    assert float(rows[1]["target_pct"]) == pytest.approx(
        25 + float(rows[0]["observed_target_delta_pp"])
    )
    assert float(rows[0]["expected_target_delta_pp"]) != pytest.approx(
        float(rows[0]["observed_target_delta_pp"])
    )
    with (tmp_path / "update_periods.csv").open(encoding="utf-8", newline="") as stream:
        periods = list(csv.DictReader(stream))
    assert len(periods) == 1
    assert int(periods[0]["rollouts"]) == 2
    assert (tmp_path / "paired_updates.pdf").read_bytes().startswith(b"%PDF")
