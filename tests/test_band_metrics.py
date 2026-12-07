from dataclasses import replace

import numpy as np
import pytest

from tp_final_rl.band_metrics import (
    GRID_FRACTIONS,
    GRID_STEPS,
    INACTION_FRACTIONS,
    band_error,
    band_policy,
    exact_grid_targets,
    grid_targets,
    growth_gap,
    inaction_share,
    merton_error,
    near_band_error,
    reversal_variation,
    terminal_log_growth,
)
from tp_final_rl.discrete_actions import NO_TRADE, ActionSet, action_targets
from tp_final_rl.dp import BandSolution, solve_band
from tp_final_rl.env import MONTHLY_TEN_YEARS, FloatArray, PortfolioEnv

CONFIG = replace(MONTHLY_TEN_YEARS, cost=0.005, random_initial_fraction=True)


@pytest.fixture(scope="module")
def solution() -> BandSolution:
    return solve_band(CONFIG, grid_size=401)


def hold(observations: FloatArray) -> FloatArray:
    return observations[:, 0].copy()


def test_exact_policy_scores_perfectly(solution: BandSolution) -> None:
    targets = grid_targets(band_policy(solution), CONFIG)
    assert targets.shape == (len(GRID_STEPS), len(GRID_FRACTIONS))
    assert band_error(targets, solution) == 0
    assert near_band_error(targets, solution) == 0
    assert reversal_variation(targets) == pytest.approx(0, abs=1e-12)
    assert inaction_share(band_policy(solution), solution) == 1


def test_band_error_of_a_constant_policy(solution: BandSolution) -> None:
    targets = np.full((len(GRID_STEPS), len(GRID_FRACTIONS)), 0.5)
    expected = np.abs(0.5 - exact_grid_targets(solution)).mean()
    assert band_error(targets, solution) == pytest.approx(expected)
    assert merton_error(targets, CONFIG) == pytest.approx(0, abs=1e-12)
    # A constant target holds only within half a point of itself.
    fractions = INACTION_FRACTIONS
    inside = (fractions >= solution.lower[0]) & (fractions <= solution.upper[0])
    holding = inside & (np.abs(fractions - 0.5) <= 0.005 + 1e-12)
    share = inaction_share(lambda obs: np.full(len(obs), 0.5), solution)
    assert share == pytest.approx(holding.sum() / inside.sum())
    assert 0 < share < 0.2


def test_relative_no_trade_counts_as_inaction(solution: BandSolution) -> None:
    def never_trade(observations: FloatArray) -> FloatArray:
        actions = np.full(len(observations), NO_TRADE)
        return action_targets(ActionSet.RELATIVE, actions, observations[:, 0], 2.0)

    assert inaction_share(never_trade, solution) == 1
    assert inaction_share(hold, solution) == 1


def test_reversal_variation_penalizes_zigzags_but_not_monotone_steps() -> None:
    staircase = np.floor(GRID_FRACTIONS * 4) / 4
    zigzag = np.where(np.arange(len(GRID_FRACTIONS)) % 2 == 0, 0.4, 0.6)
    assert reversal_variation(staircase[None, :]) == pytest.approx(0)
    assert reversal_variation(zigzag[None, :]) == pytest.approx(0.2 * (len(GRID_FRACTIONS) - 1))


def test_band_policy_matches_the_solution_along_an_episode(solution: BandSolution) -> None:
    env = PortfolioEnv(CONFIG)
    obs, _ = env.reset(seed=5)
    policy = band_policy(solution)
    for step in range(CONFIG.horizon):
        target = policy(obs[None, :])[0]
        assert target == solution.policy(step, obs[0])
        obs, *_ = env.step(np.array([target]))


def test_log_growth_adds_rewards_and_pairs_paths(solution: BandSolution) -> None:
    seeds = [1, 2, 3, 4]
    holding = terminal_log_growth(hold, CONFIG, seeds)
    env = PortfolioEnv(CONFIG)
    obs, _ = env.reset(seed=2)
    total = 0.0
    for _ in range(CONFIG.horizon):
        obs, reward, *_ = env.step(obs[:1].copy())
        total += reward
    assert holding[1] == pytest.approx(total)

    band = terminal_log_growth(band_policy(solution), CONFIG, seeds)
    gap = growth_gap(holding, band)
    assert gap.gap_bp == pytest.approx(10_000 * (band - holding).mean())
    assert growth_gap(band, band).gap_bp == 0
    assert growth_gap(band, band).ci95_half_width_bp == 0
