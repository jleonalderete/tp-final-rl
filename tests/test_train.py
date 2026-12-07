"""Tests for the PPO environment adapter and training entry point."""

import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from stable_baselines3 import PPO
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from tp_final_rl.env import FloatArray, PortfolioConfig
from tp_final_rl.train import RewardMode, _build_ppo, _evaluate_policy, _training_env, main


@pytest.mark.parametrize("mode", ["antithetic", "independent"])
@pytest.mark.parametrize("horizon", [1, 365])
def test_two_shock_training_rewards_share_the_first_market_path(
    mode: RewardMode, horizon: int
) -> None:
    config = PortfolioConfig(mu=0.09, horizon=horizon)
    env = _training_env(config, mode)
    single = _training_env(config)
    for seed in (11, 22, 11):
        primary = np.random.default_rng(seed)
        secondary = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))
        for reset_seed in (seed, None):
            _, info = env.reset(seed=reset_seed)
            single.reset(seed=reset_seed)
            realized = []
            for day in range(horizon):
                action = np.array([((day + 3) % 9 - 4) / 4])
                obs, reward, done, truncated, info = env.step(action)
                reference_obs, first, _, _, reference_info = single.step(action)
                np.testing.assert_array_equal(obs, reference_obs)
                assert info == reference_info
                assert done == (day == horizon - 1)
                assert not truncated
                shock = primary.standard_normal()
                second = -shock if mode == "antithetic" else secondary.standard_normal()
                risky = math.exp(
                    (config.mu - config.sigma**2 / 2) * config.dt
                    + config.sigma * math.sqrt(config.dt) * second
                )
                target = info["target_fraction"]
                other = math.log(target * risky + (1 - target) * math.exp(config.r * config.dt))
                assert reward == pytest.approx((float(first) + other) / 2, abs=1e-14)
                realized.append(float(first))
            assert math.exp(math.fsum(realized)) == pytest.approx(info["wealth"])
    env.close()
    single.close()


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
    assert model.n_steps == 1000
    observations = np.array([[0.0, 1.0], [0.35, 0.82], [0.9, 0.1]])
    actions, _ = model.predict(observations, deterministic=True)
    np.testing.assert_array_equal(actions, np.full((3, 1), -0.5))
    env.close()


def test_fraction_only_actor_masks_training_and_inference_but_preserves_critic(
    tmp_path: Path,
) -> None:
    env = _training_env(PortfolioConfig())
    plain = _build_ppo(env, seed=11)
    masked = _build_ppo(env, seed=11, hide_actor_time=True)
    for p, q in zip(plain.policy.parameters(), masked.policy.parameters(), strict=True):
        assert torch.equal(p, q)
    obs = torch.tensor([[0.4, 0.0], [0.4, 0.5], [0.4, 1.0], [0.7, 0.0]])
    # A fresh zero head is constant even when the actor can see the time.
    for model in (plain, masked):
        head = model.policy.action_net
        assert isinstance(head, torch.nn.Linear)
        with torch.no_grad():
            head.weight.fill_(0.08)
    values = plain.policy.predict_values(obs)
    assert not torch.equal(values[0], values[2])
    base_actions = plain.policy.get_distribution(obs).mode()
    assert not torch.equal(base_actions[0], base_actions[2])
    path = tmp_path / "policy.zip"
    masked.save(path)
    for model in (masked, PPO.load(path, device="cpu")):
        actions, _ = model.predict(obs.numpy(), deterministic=True)
        np.testing.assert_allclose(actions[:3], actions[:1].repeat(3, axis=0), atol=1e-7)
        assert abs(actions[0, 0] - actions[3, 0]) > 1e-5
        acts, critic, _ = model.policy(obs, deterministic=True)
        torch.testing.assert_close(acts, torch.as_tensor(actions, dtype=acts.dtype))
        torch.testing.assert_close(critic, values)
        critic, likelihood, _ = model.policy.evaluate_actions(obs, torch.zeros_like(acts))
        torch.testing.assert_close(critic, values)
        torch.testing.assert_close(likelihood[:3], likelihood[0].expand(3))
    env.close()


def test_policy_evaluation_matches_merton_on_each_shared_path() -> None:
    def predict(observations: FloatArray) -> FloatArray:
        return np.zeros((observations.shape[0], 1))

    config = PortfolioConfig(horizon=5)
    metrics = _evaluate_policy(predict, config, episodes=8, seed=42)
    assert metrics == _evaluate_policy(predict, config, episodes=8, seed=42)
    assert metrics["mean_risky_fraction_pct"] == pytest.approx(50)
    assert metrics["action_mae_pp"] == pytest.approx(0)
    assert metrics["expected_shortfall_bp"] == pytest.approx(0)
    assert metrics["paired_gap_bp"] == pytest.approx(0)
    assert metrics["paired_ci95_half_width_bp"] == pytest.approx(0)


@pytest.mark.parametrize("option", ["--steps", "--eval-every"])
def test_cli_rejects_partial_rollout_intervals(
    option: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    directory = tmp_path / "invalid"
    monkeypatch.setattr(
        sys,
        "argv",
        ["train", "--rollout-steps", "5000", option, "6000", "--output-dir", str(directory)],
    )
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert (
        f"{option.removeprefix('--')} must be a positive multiple of rollout-steps"
        in capsys.readouterr().err
    )
    assert not directory.exists()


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
            "2000",
            "--mu",
            "0.10",
            "--sigma",
            "0.40",
            "--rollout-steps",
            "500",
            "--eval-every",
            "1000",
            "--eval-episodes",
            "2",
            "--test-episodes",
            "3",
            "--output-dir",
            str(directory),
        ],
        check=True,
    )
    settings = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    assert settings["seeds"] == [11]
    assert settings["steps"] == 2000
    assert settings["rollout_steps"] == 500
    assert settings["environment"]["horizon"] == 365
    assert settings["environment"]["mu"] == 0.10
    assert settings["environment"]["sigma"] == 0.40
    seed_directory = directory / "seed_11"
    with (seed_directory / "metrics.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [(row["split"], int(row["steps"])) for row in rows] == [
        ("eval", 0),
        ("eval", 1000),
        ("eval", 2000),
        ("test", 2000),
    ]
    assert float(rows[0]["mean_risky_fraction_pct"]) == pytest.approx(25)
    assert float(rows[0]["action_mae_pp"]) == pytest.approx(25)
    assert {int(row["seed"]) for row in rows[:-1]} == {settings["eval_seed"]}
    assert int(rows[-1]["seed"]) == settings["test_seed"]
    assert int(rows[-1]["episodes"]) == 3
    markdown = (seed_directory / "checkpoints.md").read_text(encoding="utf-8")
    assert "| eval | 0 | 25.00 | 50.00 |" in markdown
    assert "| test | 2000 |" in markdown

    event_directory = seed_directory / "tensorboard" / "evaluation"
    event_log = EventAccumulator(str(event_directory)).Reload()
    fractions = event_log.Scalars("eval/mean_risky_fraction_pct")
    assert [event.step for event in fractions] == [0, 1000, 2000]
    assert fractions[0].value == pytest.approx(25)

    model = PPO.load(seed_directory / "model.zip", device="cpu")
    assert model.num_timesteps == 2000
    assert model.n_steps == 500
    assert model.gamma == 1.0
    action, _ = model.predict(np.array([0.0, 1.0]), deterministic=True)
    assert model.action_space.contains(action)
    assert float(action[0]) != pytest.approx(-0.5, abs=1e-5)
