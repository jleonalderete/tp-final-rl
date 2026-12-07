"""Tests for the frictionless portfolio benchmark."""

import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tp_final_rl.env import PortfolioConfig, PortfolioEnv
from tp_final_rl.evaluate import (
    _daily_reference,
    _episode_returns,
    _fraction_grid,
    _merton_fraction,
    _summarize,
)


@pytest.mark.parametrize("points", [4, 5])
def test_fraction_grid_includes_merton_and_endpoints(points: int) -> None:
    merton = _merton_fraction(PortfolioConfig())
    fractions = _fraction_grid(points, merton)
    assert fractions[0] == 0
    assert fractions[-1] == 1
    assert np.count_nonzero(fractions == merton) == 1
    assert np.all(np.diff(fractions) > 0)
    assert fractions.size == 5


def test_replayed_returns_match_direct_rollouts_on_shared_paths() -> None:
    config = PortfolioConfig(horizon=5, initial_wealth=17, initial_risky_fraction=0.7)
    fractions = np.array([0.0, 0.29, 0.5, 1.0])
    replayed = _episode_returns(config, fractions, episodes=3, seed=42)
    np.testing.assert_array_equal(
        replayed, _episode_returns(config, fractions, episodes=3, seed=42)
    )
    np.testing.assert_allclose(replayed[:, 0], config.r * config.dt * config.horizon, atol=1e-15)
    assert np.unique(replayed[:, -1]).size == 3
    for column, fraction in enumerate(fractions):
        env = PortfolioEnv(config)
        action = np.array([fraction])
        for episode in range(replayed.shape[0]):
            env.reset(seed=42 if episode == 0 else None)
            rewards = [env.step(action)[1] for _ in range(config.horizon)]
            assert replayed[episode, column] == pytest.approx(math.fsum(rewards), abs=1e-14)
        env.close()


def test_default_daily_optimum_matches_merton_and_endpoints_have_exact_means() -> None:
    config = PortfolioConfig()
    merton = _merton_fraction(config)
    daily_optimum, expected = _daily_reference(config, np.array([0.0, merton, 1.0]), merton)
    assert daily_optimum == pytest.approx(0.5, abs=1e-10)
    assert expected[0] == pytest.approx(config.r)
    assert expected[2] == pytest.approx(config.mu - config.sigma**2 / 2)
    assert expected[1] > expected[0]


def test_asymmetric_discrete_optimum_differs_from_continuous_merton() -> None:
    config = PortfolioConfig(mu=0.05, dt=1, horizon=1)
    merton = _merton_fraction(config)
    daily_optimum, _ = _daily_reference(config, np.array([merton]), merton)
    assert merton == pytest.approx(0.75)
    assert daily_optimum == pytest.approx(0.75185, abs=1e-5)


@pytest.mark.parametrize(("mu", "expected_optimum"), [(0.01, 0.0), (0.07, 1.0)])
def test_constrained_optima_include_exact_boundaries(mu: float, expected_optimum: float) -> None:
    config = PortfolioConfig(mu=mu)
    merton = _merton_fraction(config)
    daily_optimum, _ = _daily_reference(config, np.array([0.0, 1.0]), merton)
    assert merton == daily_optimum == expected_optimum


def test_paired_interval_uses_variation_of_the_within_episode_differences() -> None:
    # Large shared variation cancels in the paired differences [1, 2, 3].
    returns = np.array([[2.0, 1.0], [102.0, 100.0], [13.0, 10.0]])
    stats = _summarize(returns, merton_index=0)
    assert stats.mean[1] == pytest.approx(37.0)
    np.testing.assert_array_equal(stats.gap, [0.0, 2.0])
    assert stats.gap_margin[0] == 0
    assert stats.gap_margin[1] == pytest.approx(1.959963984540054 / math.sqrt(3))


def test_cli_writes_reproducible_run_artifacts(tmp_path: Path) -> None:
    output = tmp_path / "run"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "tp_final_rl.evaluate",
            "--episodes",
            "3",
            "--grid-points",
            "4",
            "--seed",
            "7",
            "--output-dir",
            str(output),
        ],
        check=True,
    )
    metadata = json.loads((output / "config.json").read_text(encoding="utf-8"))
    assert metadata["seed"] == 7
    assert metadata["environment"]["horizon"] == 365
    assert metadata["daily_optimal_fraction"] == pytest.approx(0.5)
    with np.load(output / "returns.npz") as data:
        assert data["episode_returns"].shape == (3, 5)
        assert data["fractions"][2] == metadata["merton_fraction"]
    with (output / "summary.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 5
    assert float(rows[2]["paired_ci95_half_width"]) == 0
    assert (output / "merton_baseline.pdf").read_bytes().startswith(b"%PDF")
