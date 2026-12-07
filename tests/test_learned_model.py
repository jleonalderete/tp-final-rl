import math
from dataclasses import replace

import numpy as np
import pytest

from tp_final_rl.dp import solve_band
from tp_final_rl.env import MONTHLY_TEN_YEARS
from tp_final_rl.learned_model import estimate_market, plan_with_sample

CONFIG = replace(MONTHLY_TEN_YEARS, cost=0.005)


def test_estimate_recovers_drift_and_volatility_from_a_long_sample() -> None:
    rng = np.random.default_rng(1)
    log_returns = (0.04 - 0.20**2 / 2) / 12 + 0.20 / math.sqrt(12) * rng.standard_normal(2_000_000)
    mu, sigma = estimate_market(log_returns, 1 / 12)
    assert mu == pytest.approx(0.04, abs=0.002)
    assert sigma == pytest.approx(0.20, abs=0.001)


def test_following_the_optimal_band_reproduces_its_value() -> None:
    exact = solve_band(CONFIG, 801)
    followed = solve_band(CONFIG, 801, fixed_band=(exact.lower, exact.upper))
    fractions = np.linspace(0, 2, 21)
    np.testing.assert_allclose(followed.value(0, fractions), exact.value(0, fractions))


def test_any_other_band_is_worth_less_than_the_optimal_one() -> None:
    exact = solve_band(CONFIG, 801)
    horizon = CONFIG.horizon
    for lower, upper in ((0.5, 0.5), (0.2, 0.9), (0.0, 2.0), (0.6, 0.8)):
        band = (np.full(horizon, lower), np.full(horizon, upper))
        followed = solve_band(CONFIG, 801, fixed_band=band)
        assert followed.value(0, 0.5) < exact.value(0, 0.5)


def test_planning_improves_with_the_sample_size() -> None:
    exact = solve_band(CONFIG, 801)
    losses = {}
    for steps in (120, 1_200_000):
        results = [plan_with_sample(CONFIG, steps, seed) for seed in range(8)]
        assert all(result.value_loss >= -1e-12 for result in results)
        losses[steps] = np.mean([result.value_loss for result in results])
        if steps == 1_200_000:
            assert all(abs(result.lower - exact.lower[0]) < 0.05 for result in results)
    assert losses[1_200_000] < losses[120] / 100


def test_leveraged_targets_that_reach_ruin_are_dropped_from_the_grid() -> None:
    # At this volatility a 2x target is ruined at the extreme quadrature nodes.
    solution = solve_band(replace(CONFIG, sigma=0.6), 801)
    assert solution.actions[-1] < 2
    assert np.all(np.isfinite(solution.continuation))
    assert np.all(solution.upper <= solution.actions[-1])
