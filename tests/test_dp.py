import math
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest

from tp_final_rl.dp import BandSolution, gerhold_half_width, solve_band
from tp_final_rl.env import (
    COST_LEVELS,
    LEVERAGED_MONTHLY_TEN_YEARS,
    MONTHLY_TEN_YEARS,
    PortfolioConfig,
    PortfolioEnv,
)

type Policy = Callable[[int, float], float]


@pytest.fixture(scope="module")
def solutions() -> dict[float, BandSolution]:
    return {cost: solve_band(replace(MONTHLY_TEN_YEARS, cost=cost)) for cost in COST_LEVELS}


def test_without_costs_the_band_collapses_to_merton(
    solutions: dict[float, BandSolution],
) -> None:
    solution = solutions[0.0]
    grid_step = solution.actions[1] - solution.actions[0]
    np.testing.assert_allclose(solution.lower, 0.5, atol=grid_step)
    np.testing.assert_array_equal(solution.lower, solution.upper)
    # Monthly rebalancing shifts the leveraged optimum slightly below the continuous 1.5.
    leveraged = solve_band(LEVERAGED_MONTHLY_TEN_YEARS)
    assert leveraged.lower[0] == leveraged.upper[0] == pytest.approx(1.5, abs=0.01)


def test_band_contains_merton_and_widens_with_cost(
    solutions: dict[float, BandSolution],
) -> None:
    lowers = [solutions[cost].lower[0] for cost in COST_LEVELS]
    uppers = [solutions[cost].upper[0] for cost in COST_LEVELS]
    assert all(lower <= 0.5 <= upper for lower, upper in zip(lowers, uppers, strict=True))
    assert np.all(np.diff(lowers) < 0)
    assert np.all(np.diff(uppers) > 0)


@pytest.mark.parametrize("cost", COST_LEVELS[1:])
def test_band_at_start_matches_gerhold(solutions: dict[float, BandSolution], cost: float) -> None:
    half_width = gerhold_half_width(0.5, cost)
    assert solutions[cost].lower[0] == pytest.approx(0.5 - half_width, abs=0.015)
    assert solutions[cost].upper[0] == pytest.approx(0.5 + half_width, abs=0.015)


def test_band_widens_towards_the_horizon(solutions: dict[float, BandSolution]) -> None:
    solution = solutions[0.01]
    assert solution.lower[-1] < solution.lower[0]
    assert solution.upper[-1] > solution.upper[0]


@pytest.mark.parametrize("step", [0, 60, 119])
def test_band_policy_beats_every_grid_trade(
    solutions: dict[float, BandSolution], step: int
) -> None:
    # Checks the band structure against brute force over all grid targets.
    solution = solutions[0.01]
    cost = solution.config.cost
    fractions = np.linspace(0, 2.4, 97)
    targets = solution.actions[:, None]
    side = np.sign(targets - fractions)
    brute_force = np.log1p(cost * side * fractions) - np.log1p(cost * side * targets)
    brute_force += solution.continuation[step][:, None]
    assert np.all(solution.value(step, fractions) >= brute_force.max(axis=0) - 1e-12)


def test_dp_requires_positive_volatility() -> None:
    with pytest.raises(ValueError, match="sigma"):
        solve_band(replace(MONTHLY_TEN_YEARS, sigma=0))


def _terminal_log_growth(config: PortfolioConfig, policy: Policy, episodes: int) -> np.ndarray:
    """Play a policy in the environment on seeds 0..episodes-1, shared across policies."""
    env = PortfolioEnv(config)
    growth = np.empty(episodes)
    for episode in range(episodes):
        obs, _ = env.reset(seed=episode)
        total = 0.0
        for step in range(config.horizon):
            obs, reward, _, _, _ = env.step(np.array([policy(step, float(obs[0]))]))
            total += reward
        growth[episode] = total
    return growth


@pytest.mark.parametrize(("cost", "initial_fraction"), [(0.01, 0.0), (0.005, 1.0)])
def test_environment_reproduces_dp_value_and_band_beats_baselines(
    cost: float, initial_fraction: float
) -> None:
    config = replace(MONTHLY_TEN_YEARS, cost=cost, initial_risky_fraction=initial_fraction)
    solution = solve_band(config)
    episodes = 1000
    band = _terminal_log_growth(config, solution.policy, episodes)
    standard_error = band.std(ddof=1) / math.sqrt(episodes)
    expected = float(solution.value(0, initial_fraction))
    assert abs(band.mean() - expected) < 3 * standard_error

    baselines: dict[str, Policy] = {
        "always rebalance to Merton": lambda _step, _fraction: 0.5,
        "never trade": lambda _step, fraction: fraction,
    }
    for name, policy in baselines.items():
        difference = band - _terminal_log_growth(config, policy, episodes)
        paired_error = difference.std(ddof=1) / math.sqrt(episodes)
        assert difference.mean() > 3 * paired_error, name
