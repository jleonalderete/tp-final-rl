"""Discrete action sets on top of the portfolio environment, for value-based agents.

The wrapper only translates a discrete choice into the environment's continuous target
fraction; prices, costs, and rewards come from ``PortfolioEnv`` unchanged. Two sets:

- ``ActionSet.TARGET``: jump to one of 81 evenly spaced target fractions, from zero to
  the largest allowed fraction (2.5 percentage points apart when that is 200%).
- ``ActionSet.RELATIVE``: keep the current fraction, or buy or sell 1, 2.5, 5, 10, or 25
  percentage points, clipped to the allowed range. "No trade" is an explicit action.
"""

from enum import StrEnum
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from tp_final_rl.env import FloatArray, PortfolioEnv

type IntArray = NDArray[np.int64]

TARGET_COUNT = 81
"""Number of target fractions in ``ActionSet.TARGET``."""

MOVES = (0.0, -0.25, -0.10, -0.05, -0.025, -0.01, 0.01, 0.025, 0.05, 0.10, 0.25)
"""Changes of the risky fraction in ``ActionSet.RELATIVE``; index 0 is "no trade"."""

NO_TRADE = 0
"""Index of the action that keeps the current fraction in ``ActionSet.RELATIVE``."""


class ActionSet(StrEnum):
    """How a discrete action is turned into a target fraction."""

    TARGET = "target"
    RELATIVE = "relative"


def action_count(action_set: ActionSet) -> int:
    """Return the number of discrete actions of an action set."""
    return TARGET_COUNT if action_set is ActionSet.TARGET else len(MOVES)


def action_targets(
    action_set: ActionSet, actions: IntArray, fractions: FloatArray, max_fraction: float
) -> FloatArray:
    """Translate discrete actions into target risky fractions.

    Args:
        action_set: Action set the indices belong to.
        actions: Action indices, any shape.
        fractions: Risky fractions before trading, with the shape of ``actions``. Only the
            relative set uses them.
        max_fraction: Largest allowed target fraction.

    Returns:
        Target fractions in ``[0, max_fraction]``, with the shape of ``actions``. A relative
        "no trade" returns the current fraction exactly, unless the fraction drifted above
        ``max_fraction``, where the clip forces a sale.
    """
    indices = np.asarray(actions, dtype=np.int64)
    if action_set is ActionSet.TARGET:
        return np.linspace(0.0, max_fraction, TARGET_COUNT)[indices]
    moved = np.asarray(fractions, dtype=np.float64) + np.asarray(MOVES)[indices]
    return np.clip(moved, 0.0, max_fraction)


class DiscreteActions(gym.ActionWrapper[FloatArray, np.int64, FloatArray]):
    """Expose ``PortfolioEnv`` with a discrete action space; dynamics are untouched.

    Args:
        env: Portfolio environment to wrap.
        action_set: How discrete actions map to target fractions.
    """

    def __init__(self, env: PortfolioEnv, action_set: ActionSet) -> None:
        super().__init__(env)
        self.action_set = action_set
        self.max_fraction = env.config.max_risky_fraction
        self.action_space = spaces.Discrete(action_count(action_set))
        self._fraction = env.config.initial_risky_fraction

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[FloatArray, dict[str, Any]]:
        """Reset the wrapped environment and remember the initial fraction.

        Args:
            seed: Market seed passed to the environment.
            options: Reset options passed to the environment.

        Returns:
            Initial observation and diagnostics.
        """
        obs, info = self.env.reset(seed=seed, options=options)
        self._fraction = float(obs[0])
        return obs, info

    def step(self, action: np.int64) -> tuple[FloatArray, float, bool, bool, dict[str, Any]]:
        """Trade to the target the action stands for, then step the environment.

        Args:
            action: Index of the discrete action.

        Returns:
            The environment's observation, reward, termination, truncation, and diagnostics.
        """
        obs, reward, terminated, truncated, info = super().step(action)
        self._fraction = float(obs[0])
        return obs, float(reward), terminated, truncated, info

    def action(self, action: np.int64) -> FloatArray:
        """Return the environment action, shape (1,), for a discrete action index.

        Args:
            action: Index of the discrete action.

        Returns:
            Target fraction given the fraction before trading.
        """
        return action_targets(
            self.action_set, np.array([action]), np.array([self._fraction]), self.max_fraction
        )
