"""Exact dynamic-programming benchmark for the discrete-time portfolio problem.

Solves the same problem as the environment, by backward induction and written
independently of it, so that agreement between both is a check on each. The state is
the risky fraction before trading, ``x``, and the step ``t``; the value ``V_t(x)`` is the
largest expected log growth of wealth from step ``t`` to the horizon.

Write ``J_t(a)`` for the expected value of ending the trade at fraction ``a``: the
step's expected log market growth plus ``V_{t+1}`` at the fraction after returns. A
purchase to ``a`` multiplies wealth by ``(1 + c x) / (1 + c a)``, so its value
``log(1 + c x) + J_t(a) - log(1 + c a)`` is maximized at a target that does not depend
on ``x``; the same holds for sales with ``-c``. These two targets are the edges of the
no-trade band: below the lower edge buy up to it, above the upper edge sell down to it,
and in between do nothing. That structure is exact when ``J_t`` is concave, which holds
for log utility (Davis and Norman, 1990).
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from tp_final_rl.env import PortfolioConfig

type FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class BandSolution:
    """Optimal no-trade band and values for every step of an episode.

    Attributes:
        config: Problem solved, including the cost and the largest allowed fraction.
        actions: Grid of target fractions where the continuation is computed, shape (n,).
        continuation: ``J_t`` on the grid for every step, shape (horizon, n).
        lower: Lower band edge for every step, shape (horizon,).
        upper: Upper band edge for every step, shape (horizon,).
    """

    config: PortfolioConfig
    actions: FloatArray
    continuation: FloatArray
    lower: FloatArray
    upper: FloatArray

    def policy(self, step: int, risky_fraction: float) -> float:
        """Return the optimal target fraction: the fraction clipped to the band.

        Args:
            step: Decisions already taken in the episode, from 0 to ``horizon - 1``.
            risky_fraction: Risky fraction before trading.

        Returns:
            Target risky fraction after trading.
        """
        return float(np.clip(risky_fraction, self.lower[step], self.upper[step]))

    def value(self, step: int, risky_fraction: FloatArray | float) -> FloatArray:
        """Return ``V_t(x)``, the optimal expected log growth from ``step`` to the horizon.

        Args:
            step: Decisions already taken in the episode, from 0 to ``horizon - 1``.
            risky_fraction: Risky fractions before trading, any shape.

        Returns:
            Optimal expected log growth, with the shape of ``risky_fraction``.
        """
        return _band_value(
            np.asarray(risky_fraction, dtype=np.float64),
            self.actions,
            self.continuation[step],
            self.lower[step],
            self.upper[step],
            self.config.cost,
        )


def solve_band(
    config: PortfolioConfig,
    grid_size: int = 2001,
    quadrature_nodes: int = 41,
    *,
    fixed_band: tuple[FloatArray, FloatArray] | None = None,
) -> BandSolution:
    """Solve the no-trade band by backward induction over the episode.

    With ``fixed_band`` the edges are given instead of optimized, and the result holds
    the exact value of following that band in ``config``'s market.

    Args:
        config: Market, horizon, cost, and largest target fraction. ``sigma`` must be
            positive; the initial state and the reward options do not matter here.
        grid_size: Number of evenly spaced target fractions in ``[0, max_risky_fraction]``.
            Band edges are resolved to one grid step. Targets that reach ruin at a
            quadrature node are dropped from the grid.
        quadrature_nodes: Gauss-Hermite nodes used to integrate over the normal shock.
        fixed_band: Lower and upper edges for every step, each with shape (horizon,) and
            inside ``[0, max_risky_fraction]``, to evaluate instead of the optimal band.

    Returns:
        Band edges, continuation values, and the grid they are computed on.

    Raises:
        ValueError: The volatility is not positive.
    """
    if config.sigma <= 0:
        raise ValueError("sigma must be positive")
    actions = np.linspace(0.0, config.max_risky_fraction, grid_size)
    raw_nodes, raw_weights = np.polynomial.hermite_e.hermegauss(quadrature_nodes)
    nodes = np.asarray(raw_nodes, dtype=np.float64)
    weights = np.asarray(raw_weights, dtype=np.float64) / raw_weights.sum()
    risky_growth = np.exp(
        (config.mu - config.sigma**2 / 2) * config.dt + config.sigma * np.sqrt(config.dt) * nodes
    )
    safe_growth = np.exp(config.r * config.dt)
    # Rows are targets, columns are quadrature nodes.
    # Leveraged targets that reach ruin at a quadrature node have unbounded loss; so do
    # those left too leveraged to pay for the sale back into the band.
    worst_risky_value = actions * risky_growth.min()
    worst_growth = worst_risky_value + (1 - actions) * safe_growth
    actions = actions[worst_growth > config.cost * worst_risky_value]
    grid_size = len(actions)
    risky_value = actions[:, None] * risky_growth[None, :]
    portfolio_growth = risky_value + (1 - actions[:, None]) * safe_growth
    next_fraction: FloatArray = risky_value / portfolio_growth
    log_growth = np.log(portfolio_growth) @ weights

    horizon = config.horizon
    continuation = np.empty((horizon, grid_size))
    lower = np.empty(horizon)
    upper = np.empty(horizon)
    next_value = np.zeros_like(next_fraction)
    for step in reversed(range(horizon)):
        continuation[step] = log_growth + next_value @ weights
        if fixed_band is None:
            lower[step], upper[step] = _band_edges(actions, continuation[step], config.cost)
        else:
            lower[step] = min(fixed_band[0][step], actions[-1])
            upper[step] = min(fixed_band[1][step], actions[-1])
        if step > 0:
            next_value = _band_value(
                next_fraction, actions, continuation[step], lower[step], upper[step], config.cost
            )
    return BandSolution(config, actions, continuation, lower, upper)


def gerhold_half_width(merton_fraction: float, cost: float) -> float:
    """Return the leading-order half-width of the no-trade band around Merton's fraction.

    Gerhold, Guasoni, Muhle-Karbe, and Schachermayer (2014) give
    ``(3 / 4 * pi**2 * (1 - pi)**2 * eps)**(1/3)`` for a round-trip spread ``eps``;
    a cost ``c`` per side is a spread of ``2 c``.

    Args:
        merton_fraction: Cost-free optimal fraction ``pi``.
        cost: Proportional cost per side.

    Returns:
        Half-width of the band, in units of risky fraction.
    """
    return float((1.5 * merton_fraction**2 * (1 - merton_fraction) ** 2 * cost) ** (1 / 3))


def _band_edges(actions: FloatArray, continuation: FloatArray, cost: float) -> tuple[float, float]:
    """Return the buy and sell targets, the edges of the band, for one step."""
    lower = actions[np.argmax(continuation - np.log1p(cost * actions))]
    upper = actions[np.argmax(continuation - np.log1p(-cost * actions))]
    return float(lower), float(upper)


def _band_value(
    risky_fraction: FloatArray,
    actions: FloatArray,
    continuation: FloatArray,
    lower: float,
    upper: float,
    cost: float,
) -> FloatArray:
    """Return the optimal value at arbitrary fractions, given one step's continuation."""
    target = np.clip(risky_fraction, lower, upper)
    continuation_at_target = np.interp(target, actions, continuation)
    # The trade factor (1 + c s x) / (1 + c s a) for buys (x < a) and sales (x > a).
    trade_cost = np.where(
        risky_fraction < lower,
        np.log1p(cost * risky_fraction) - np.log1p(cost * target),
        np.where(
            risky_fraction > upper,
            np.log1p(-cost * risky_fraction) - np.log1p(-cost * target),
            0.0,
        ),
    )
    return continuation_at_target + trade_cost
