import math
from dataclasses import replace

import numba
import numpy as np
import pytest

from tp_final_rl.env import PortfolioEnv
from tp_final_rl.fixed_fraction import (
    SWEEP_CONFIG,
    add_episode_log_growth,
    closed_form_log_growth,
    daily_log_growth,
    estimate,
    fraction_grid,
    parabola_argmax,
    simulate,
)

FRACTIONS = np.array([0.0, 0.3, 0.5, 1.0, 1.5, 2.0])
REFERENCE_INDEX = 2


def test_simulator_matches_the_environment_on_the_same_shocks() -> None:
    config = SWEEP_CONFIG
    shocks = np.empty(config.horizon)
    env_log_growth = np.empty(FRACTIONS.size)
    env = PortfolioEnv(config)
    for index, fraction in enumerate(FRACTIONS):
        env.reset(seed=7)
        total = 0.0
        for step in range(config.horizon):
            _, reward, _, _, info = env.step(np.array([fraction]))
            shocks[step] = info["shock"]
            total += reward
        env_log_growth[index] = total

    simulated = np.zeros(FRACTIONS.size)
    add_episode_log_growth(
        shocks,
        FRACTIONS,
        (config.mu - config.sigma**2 / 2) * config.dt,
        config.sigma * math.sqrt(config.dt),
        math.exp(config.r * config.dt),
        simulated,
    )
    np.testing.assert_allclose(simulated, env_log_growth, rtol=0, atol=1e-12)


def test_results_depend_on_the_seed_but_not_on_the_thread_count() -> None:
    config = replace(SWEEP_CONFIG, horizon=20)
    episodes = 25_000  # spans several chunks, the last one partial
    default_threads = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        single = simulate(config, FRACTIONS, REFERENCE_INDEX, episodes, seed=3)
    finally:
        numba.set_num_threads(default_threads)
    parallel = simulate(config, FRACTIONS, REFERENCE_INDEX, episodes, seed=3)
    other = simulate(config, FRACTIONS, REFERENCE_INDEX, episodes, seed=4)
    assert single.episodes == parallel.episodes == episodes
    np.testing.assert_array_equal(single.log_growth, parallel.log_growth)
    np.testing.assert_array_equal(single.difference_squares, parallel.difference_squares)
    assert not np.array_equal(single.log_growth, other.log_growth)


def test_simulated_means_agree_with_the_daily_expectation() -> None:
    config = SWEEP_CONFIG
    moments = simulate(config, FRACTIONS, REFERENCE_INDEX, 20_000, seed=0)
    stats = estimate(moments)
    expected = daily_log_growth(config, FRACTIONS)
    # Five interval half-widths make a false failure practically impossible.
    assert np.all(np.abs(stats.mean - expected) < 5 * stats.margin)
    expected_difference = expected - expected[REFERENCE_INDEX]
    assert np.all(np.abs(stats.difference - expected_difference) <= 5 * stats.difference_margin)
    assert stats.difference[REFERENCE_INDEX] == 0


def test_fine_grid_merges_with_the_coarse_grid_without_duplicates() -> None:
    coarse = fraction_grid(2.0, 0.025, None, 0.0)
    merged = fraction_grid(2.0, 0.025, (0.45, 0.55), 0.005)
    assert coarse.size == 81
    # 21 fine points, five of which are already on the coarse grid.
    assert merged.size == 81 + 16
    assert np.all(np.diff(merged) > 0)
    assert np.all(np.isin(coarse, merged))
    assert 0.505 in merged
    assert 0.575 in merged


def test_parabola_peak_recovers_a_known_vertex() -> None:
    fractions = np.linspace(0.0, 1.0, 41)
    values = 0.02 + 0.03 * fractions - 0.03 * fractions**2  # peak at 0.5
    values[fractions > 0.8] = -1.0  # outside the window, so it must be ignored
    assert parabola_argmax(fractions, values, (0.3, 0.7)) == pytest.approx(0.5, abs=1e-12)


def test_daily_expectation_is_exact_at_the_edges_and_peaks_at_merton() -> None:
    config = SWEEP_CONFIG
    fractions = np.linspace(0.0, 2.0, 81)
    daily = daily_log_growth(config, fractions)
    years = config.horizon * config.dt
    assert daily[0] == pytest.approx(config.r * years, abs=1e-12)
    # Fully invested, log growth is the GBM drift without any rebalancing effect.
    assert daily[40] == pytest.approx((config.mu - config.sigma**2 / 2) * years, abs=1e-10)
    assert fractions[daily.argmax()] == pytest.approx(config.merton_fraction)
    # Discrete rebalancing costs little against the continuous-time formula.
    np.testing.assert_allclose(daily, closed_form_log_growth(config, fractions), atol=2e-4)
