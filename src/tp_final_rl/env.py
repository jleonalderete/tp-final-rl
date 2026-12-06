"""Portfolio allocation with exact geometric Brownian returns and proportional costs."""

import math
from dataclasses import dataclass, replace
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.error import ResetNeeded
from numpy.typing import NDArray

type FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class PortfolioConfig:
    """Fixed market and episode parameters, with rates expressed in annual units.

    The defaults reproduce daily, one-year, cost-free episodes without leverage.

    Attributes:
        mu: Risky asset's annual GBM price drift.
        r: Annual continuously compounded rate, earned on cash and paid on borrowing.
        sigma: Annualized risky volatility; zero supports deterministic diagnostics.
        dt: Years represented by one step.
        horizon: Number of decisions per episode.
        initial_wealth: Positive initial wealth in arbitrary currency units.
        initial_risky_fraction: Fraction held in the risky asset at reset.
        cost: Proportional cost per side, as a fraction of the risky value traded.
        max_risky_fraction: Largest target fraction; values above one borrow at ``r``.
        random_initial_fraction: Draw the initial fraction uniformly in
            ``[0, max_risky_fraction]`` at every reset instead of using
            ``initial_risky_fraction``.
        control_variate: Subtract ``target * sigma * sqrt(dt) * shock`` from each reward.
            The term has zero mean, so expected rewards and optimal policies are unchanged.
    """

    mu: float = 0.04
    r: float = 0.02
    sigma: float = 0.20
    dt: float = 1 / 365
    horizon: int = 365
    initial_wealth: float = 1.0
    initial_risky_fraction: float = 0.0
    cost: float = 0.0
    max_risky_fraction: float = 1.0
    random_initial_fraction: bool = False
    control_variate: bool = False

    def __post_init__(self) -> None:
        """Reject non-finite values and unsupported parameter domains."""
        for name in (
            "mu",
            "r",
            "sigma",
            "dt",
            "initial_wealth",
            "initial_risky_fraction",
            "cost",
            "max_risky_fraction",
        ):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if self.sigma < 0:
            raise ValueError("sigma must be nonnegative")
        if self.dt <= 0:
            raise ValueError("dt must be positive")
        if self.initial_wealth <= 0:
            raise ValueError("initial_wealth must be positive")
        if self.max_risky_fraction <= 0:
            raise ValueError("max_risky_fraction must be positive")
        if not 0 <= self.initial_risky_fraction <= self.max_risky_fraction:
            raise ValueError("initial_risky_fraction must be in [0, max_risky_fraction]")
        # Selling to the largest target must leave positive wealth after costs.
        if not 0 <= self.cost * self.max_risky_fraction < 1:
            raise ValueError("cost must be nonnegative and below 1 / max_risky_fraction")
        if isinstance(self.horizon, bool) or not isinstance(self.horizon, int) or self.horizon <= 0:
            raise ValueError("horizon must be a positive integer")

    @property
    def merton_fraction(self) -> float:
        """Continuous-time optimal risky fraction ``(mu - r) / sigma**2`` without costs."""
        return (self.mu - self.r) / self.sigma**2


MONTHLY_TEN_YEARS = PortfolioConfig(dt=1 / 12, horizon=120, max_risky_fraction=2.0)
"""Monthly decisions over ten years with leverage up to 2; the setting for cost experiments."""

LEVERAGED_MONTHLY_TEN_YEARS = replace(MONTHLY_TEN_YEARS, mu=0.08)
"""The monthly setting with a Merton fraction of 1.5, so the optimum requires borrowing."""

COST_LEVELS = (0.0, 0.001, 0.0025, 0.005, 0.01)
"""Proportional costs per side used in the cost experiments."""


def rebalancing_wealth_factor(risky_fraction: float, target: float, cost: float) -> float:
    """Return post-trade wealth over pre-trade wealth after paying proportional costs.

    The cost is paid from cash, so the risky fraction after trading is exactly ``target``.
    Buying ``a * W' - x * W`` of the risky asset costs ``cost`` times that amount, which
    gives ``W' / W = (1 + cost * x) / (1 + cost * a)``; selling flips the sign of ``cost``.

    Args:
        risky_fraction: Risky fraction before trading, ``x``.
        target: Risky fraction after trading, ``a``.
        cost: Proportional cost per side.

    Returns:
        The factor ``W' / W``; it equals one when ``target == risky_fraction``.
    """
    side = math.copysign(1.0, target - risky_fraction) if target != risky_fraction else 0.0
    return (1 + cost * side * risky_fraction) / (1 + cost * side * target)


class PortfolioEnv(gym.Env[FloatArray, FloatArray]):
    """Allocate wealth between a GBM asset and a risk-free asset with proportional costs.

    Actions are one-element arrays specifying a target risky fraction in
    ``[0, max_risky_fraction]``. Observations contain the risky fraction before trading
    and normalized remaining time. Each step pays the trading cost, generates returns,
    and rewards log wealth growth. The finite horizon ends with termination, without an
    extra terminal reward or liquidation cost.

    Args:
        config: Fixed market and episode settings; defaults to daily, one-year episodes.
    """

    def __init__(self, config: PortfolioConfig | None = None) -> None:
        self.metadata = {"render_modes": []}
        self.config = config if config is not None else PortfolioConfig()
        max_fraction = self.config.max_risky_fraction
        self.action_space = spaces.Box(0.0, max_fraction, shape=(1,), dtype=np.float64)
        # With leverage, losses raise the risky fraction above any finite bound.
        fraction_bound = 1.0 if max_fraction <= 1 else np.inf
        self.observation_space = spaces.Box(
            np.zeros(2), np.array([fraction_bound, 1.0]), dtype=np.float64
        )
        self._wealth = self.config.initial_wealth
        self._risky_fraction = self.config.initial_risky_fraction
        self._elapsed_days = 0
        self._needs_reset = True

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[FloatArray, dict[str, Any]]:
        """Restore the initial portfolio, optionally reseeding the market generator.

        Args:
            seed: Market seed; None continues the existing generator's sequence.
            options: Reserved Gymnasium reset options; no portfolio overrides are supported.

        Returns:
            Initial observation and portfolio diagnostics.
        """
        super().reset(seed=seed)
        self._wealth = self.config.initial_wealth
        if self.config.random_initial_fraction:
            self._risky_fraction = float(
                self.np_random.uniform(0.0, self.config.max_risky_fraction)
            )
        else:
            self._risky_fraction = self.config.initial_risky_fraction
        self._elapsed_days = 0
        self._needs_reset = False
        return self._get_obs(), self._get_info()

    def step(self, action: FloatArray) -> tuple[FloatArray, float, bool, bool, dict[str, Any]]:
        """Rebalance to the target, pay costs, simulate returns, and mark to market.

        Args:
            action: Finite real numeric array with shape (1,) and value in
                ``[0, max_risky_fraction]``.

        Returns:
            Observation, log growth reward, termination, truncation, and diagnostics.

        Raises:
            ResetNeeded: The environment has not been reset or the episode has ended.
            ValueError: The action is malformed or outside the supported interval.
            FloatingPointError: The transition cannot be represented with finite positive
                growth and wealth, which includes leveraged ruin. Portfolio and generator
                state are preserved on failure.
        """
        if self._needs_reset:
            raise ResetNeeded("Call reset before stepping or after episode termination")
        if (
            not isinstance(action, np.ndarray)
            or action.shape != (1,)
            or action.dtype.kind not in "fiu"
        ):
            raise ValueError("action must be a real numeric array with shape (1,)")
        target = float(action[0])
        config = self.config
        if not math.isfinite(target) or not 0 <= target <= config.max_risky_fraction:
            raise ValueError("action must be finite and in [0, max_risky_fraction]")

        generator_state = self.np_random.bit_generator.state
        try:
            trade_factor = rebalancing_wealth_factor(self._risky_fraction, target, config.cost)
            shock = float(self.np_random.standard_normal())
            noise = config.sigma * math.sqrt(config.dt) * shock
            risky_growth = math.exp((config.mu - config.sigma**2 / 2) * config.dt + noise)
            safe_growth = math.exp(config.r * config.dt)
            portfolio_growth = target * risky_growth + (1 - target) * safe_growth
            traded_wealth = self._wealth * trade_factor
            wealth = traded_wealth * portfolio_growth
            if not all(
                math.isfinite(value) and value > 0
                for value in (trade_factor, risky_growth, safe_growth, portfolio_growth, wealth)
            ):
                raise FloatingPointError("growth factors and wealth must be finite and positive")
            risky_fraction = target * risky_growth / portfolio_growth
            reward = math.log(trade_factor * portfolio_growth)
            if config.control_variate:
                reward -= target * noise
        except (OverflowError, FloatingPointError) as error:
            self.np_random.bit_generator.state = generator_state
            raise FloatingPointError("Portfolio transition exceeds numerical limits") from error

        turnover = abs(target - self._risky_fraction)
        cost = self._wealth - traded_wealth
        self._wealth = wealth
        self._risky_fraction = risky_fraction
        self._elapsed_days += 1
        terminated = self._elapsed_days == config.horizon
        self._needs_reset = terminated
        info = self._get_info()
        info.update(
            target_fraction=target,
            risky_growth=risky_growth,
            safe_growth=safe_growth,
            portfolio_growth=portfolio_growth,
            cost=cost,
            turnover=turnover,
            shock=shock,
        )
        return self._get_obs(), reward, terminated, False, info

    def _get_obs(self) -> FloatArray:
        return np.array(
            [
                self._risky_fraction,
                (self.config.horizon - self._elapsed_days) / self.config.horizon,
            ],
            dtype=np.float64,
        )

    def _get_info(self) -> dict[str, Any]:
        return {
            "wealth": self._wealth,
            "risky_fraction": self._risky_fraction,
            "elapsed_days": self._elapsed_days,
        }
