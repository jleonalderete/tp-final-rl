from dataclasses import replace

import numpy as np
import pytest
from gymnasium.spaces import Discrete
from gymnasium.utils.env_checker import check_env

from tp_final_rl.discrete_actions import (
    MOVES,
    NO_TRADE,
    TARGET_COUNT,
    ActionSet,
    DiscreteActions,
    action_count,
    action_targets,
)
from tp_final_rl.env import MONTHLY_TEN_YEARS, PortfolioEnv

COSTLY = replace(MONTHLY_TEN_YEARS, cost=0.005, random_initial_fraction=True)


@pytest.mark.parametrize("action_set", list(ActionSet))
def test_gymnasium_contract(action_set: ActionSet) -> None:
    env = DiscreteActions(PortfolioEnv(COSTLY), action_set)
    check_env(env, skip_render_check=True)
    assert isinstance(env.action_space, Discrete)
    assert env.action_space.n == action_count(action_set)


def test_target_actions_span_the_range_in_steps_of_two_and_a_half_points() -> None:
    targets = action_targets(ActionSet.TARGET, np.arange(TARGET_COUNT), np.zeros(TARGET_COUNT), 2.0)
    assert TARGET_COUNT == 81
    np.testing.assert_allclose(targets, 0.025 * np.arange(81))


def test_target_actions_ignore_the_current_fraction() -> None:
    actions = np.array([0, 20, 80])
    low = action_targets(ActionSet.TARGET, actions, np.zeros(3), 2.0)
    high = action_targets(ActionSet.TARGET, actions, np.full(3, 1.7), 2.0)
    np.testing.assert_array_equal(low, high)
    np.testing.assert_allclose(low, [0.0, 0.5, 2.0])


def test_relative_actions_move_by_their_size() -> None:
    fractions = np.full(len(MOVES), 0.5)
    targets = action_targets(ActionSet.RELATIVE, np.arange(len(MOVES)), fractions, 2.0)
    np.testing.assert_allclose(targets - 0.5, MOVES)
    assert MOVES[NO_TRADE] == 0
    sizes = sorted({abs(move) for move in MOVES[1:]})
    assert sizes == [0.01, 0.025, 0.05, 0.10, 0.25]
    assert sum(move > 0 for move in MOVES) == sum(move < 0 for move in MOVES) == 5


def test_relative_actions_are_clipped_to_the_allowed_range() -> None:
    sell_most = MOVES.index(-0.25)
    buy_most = MOVES.index(0.25)
    targets = action_targets(
        ActionSet.RELATIVE,
        np.array([sell_most, buy_most, NO_TRADE]),
        np.array([0.1, 1.9, 2.3]),
        2.0,
    )
    # Losses with leverage can push the fraction above the cap; holding then sells to it.
    np.testing.assert_array_equal(targets, [0.0, 2.0, 2.0])


def test_no_trade_keeps_the_fraction_exactly_and_pays_no_cost() -> None:
    env = DiscreteActions(PortfolioEnv(COSTLY), ActionSet.RELATIVE)
    obs, _ = env.reset(seed=3)
    for _ in range(12):
        fraction = obs[0]
        obs, _, _, _, info = env.step(np.int64(NO_TRADE))
        assert info["target_fraction"] == fraction
        assert info["turnover"] == 0
        assert info["cost"] == 0


@pytest.mark.parametrize("action_set", list(ActionSet))
def test_dynamics_match_the_unwrapped_environment(action_set: ActionSet) -> None:
    config = replace(COSTLY, control_variate=True)
    wrapped = DiscreteActions(PortfolioEnv(config), action_set)
    plain = PortfolioEnv(config)
    wrapped_obs, _ = wrapped.reset(seed=7)
    plain_obs, _ = plain.reset(seed=7)
    actions = np.random.default_rng(0).integers(0, action_count(action_set), config.horizon)
    wrapped_done = False
    for action in actions:
        target = action_targets(action_set, np.array([action]), plain_obs[:1], 2.0)
        wrapped_obs, wrapped_reward, wrapped_done, _, wrapped_info = wrapped.step(action)
        plain_obs, plain_reward, plain_done, _, plain_info = plain.step(target)
        np.testing.assert_array_equal(wrapped_obs, plain_obs)
        assert wrapped_reward == plain_reward
        assert wrapped_done == plain_done
        assert wrapped_info["wealth"] == plain_info["wealth"]
    assert wrapped_done
