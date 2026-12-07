"""Scores of a target policy against the exact no-trade band.

A policy here is any function from a batch of observations, shape (n, 2) with the risky
fraction and the normalized remaining time, to target fractions, shape (n,). That keeps
the scores independent of how the agent represents its actions.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from tp_final_rl.dp import BandSolution
from tp_final_rl.env import MONTHLY_TEN_YEARS, FloatArray, PortfolioConfig, PortfolioEnv

type TargetPolicy = Callable[[FloatArray], FloatArray]

GRID_FRACTIONS = np.linspace(0.0, MONTHLY_TEN_YEARS.max_risky_fraction, 81)
"""Fractions where the policy is compared with the exact band."""

GRID_STEPS = np.arange(0, int(0.9 * MONTHLY_TEN_YEARS.horizon), 6)
"""Steps where the policy is compared; the last tenth of the episode is left out."""

INACTION_FRACTIONS = np.linspace(0.0, MONTHLY_TEN_YEARS.max_risky_fraction, 401)
"""Fine grid of fractions for the inaction share at the first step."""

INACTION_TOLERANCE = 0.005
"""A target within half a percentage point of the current fraction counts as no trade."""

NEAR_BAND_MARGIN = 0.2
"""States within this distance of the band count as near it."""

# Tolerance for float rounding when comparing a target with the current fraction.
_ROUNDING = 1e-12


@dataclass(frozen=True, slots=True)
class GrowthGap:
    """Paired comparison of terminal log growth with the exact band on shared paths.

    Attributes:
        agent_log_growth: Mean terminal log growth of the policy.
        band_log_growth: Mean terminal log growth of the exact band policy.
        gap_bp: Mean of band minus policy, in basis points of log growth.
        ci95_half_width_bp: Half-width of the paired 95% normal interval of the gap.
    """

    agent_log_growth: float
    band_log_growth: float
    gap_bp: float
    ci95_half_width_bp: float


def grid_targets(policy: TargetPolicy, config: PortfolioConfig) -> FloatArray:
    """Return the policy's targets on the comparison grid.

    Args:
        policy: Policy to evaluate.
        config: Environment settings, for the horizon.

    Returns:
        Targets with shape (steps, fractions), for ``GRID_STEPS`` and ``GRID_FRACTIONS``.
    """
    remaining = (config.horizon - GRID_STEPS) / config.horizon
    observations = np.stack(
        np.broadcast_arrays(GRID_FRACTIONS[None, :], remaining[:, None]), axis=-1
    ).reshape(-1, 2)
    return policy(observations).reshape(len(GRID_STEPS), len(GRID_FRACTIONS))


def exact_grid_targets(solution: BandSolution) -> FloatArray:
    """Return the exact band policy on the comparison grid, shape (steps, fractions)."""
    return np.clip(
        GRID_FRACTIONS[None, :],
        solution.lower[GRID_STEPS, None],
        solution.upper[GRID_STEPS, None],
    )


def band_error(targets: FloatArray, solution: BandSolution) -> float:
    """Return the mean absolute gap between grid targets and the exact band policy."""
    return float(np.abs(targets - exact_grid_targets(solution)).mean())


def near_band_error(targets: FloatArray, solution: BandSolution) -> float:
    """Return the band error over grid states within ``NEAR_BAND_MARGIN`` of the band.

    Policies that move a bounded amount per step cannot reach the band from far away in
    one decision, so only states near it measure where they place the band.
    """
    lower = solution.lower[GRID_STEPS, None] - NEAR_BAND_MARGIN
    upper = solution.upper[GRID_STEPS, None] + NEAR_BAND_MARGIN
    near = (GRID_FRACTIONS[None, :] >= lower) & (GRID_FRACTIONS[None, :] <= upper)
    return float(np.abs(targets - exact_grid_targets(solution))[near].mean())


def merton_error(targets: FloatArray, config: PortfolioConfig) -> float:
    """Return the mean absolute gap between grid targets and Merton's fraction."""
    return float(np.abs(targets - config.merton_fraction).mean())


def reversal_variation(targets: FloatArray) -> float:
    """Return how far grid targets move back and forth between neighboring fractions.

    For each step, the total variation of the target along the fraction axis minus the
    net change from the first to the last fraction. It is zero for any monotone policy,
    such as the exact band, and grows with every reversal.

    Args:
        targets: Grid targets, shape (steps, fractions).

    Returns:
        Mean over steps, in units of risky fraction.
    """
    total = np.abs(np.diff(targets, axis=1)).sum(axis=1)
    net = np.abs(targets[:, -1] - targets[:, 0])
    return float((total - net).mean())


def inaction_share(policy: TargetPolicy, solution: BandSolution) -> float:
    """Return the share of first-step states inside the exact band where the policy holds.

    Holding means a target within ``INACTION_TOLERANCE`` of the current fraction. States
    are the points of ``INACTION_FRACTIONS`` inside the band of the first step.

    Args:
        policy: Policy to evaluate.
        solution: Exact band.

    Returns:
        Share in [0, 1].
    """
    inside = INACTION_FRACTIONS[
        (solution.lower[0] <= INACTION_FRACTIONS) & (solution.upper[0] >= INACTION_FRACTIONS)
    ]
    observations = np.column_stack((inside, np.ones_like(inside)))
    change = np.abs(policy(observations) - inside)
    return float((change <= INACTION_TOLERANCE + _ROUNDING).mean())


def band_policy(solution: BandSolution) -> TargetPolicy:
    """Return the exact band policy as a function of observations."""
    horizon = solution.config.horizon

    def policy(observations: FloatArray) -> FloatArray:
        steps = np.rint(horizon * (1 - observations[:, 1])).astype(np.int64)
        return np.clip(observations[:, 0], solution.lower[steps], solution.upper[steps])

    return policy


def terminal_log_growth(
    policy: TargetPolicy, config: PortfolioConfig, seeds: list[int]
) -> FloatArray:
    """Roll the policy out on one environment per seed and return terminal log growth.

    Args:
        policy: Policy to roll out; targets above the largest fraction are clipped.
        config: Environment settings without the control variate, so that rewards add up
            to log wealth growth; the same seeds give the same market paths.
        seeds: One market seed per path.

    Returns:
        Log of terminal over initial wealth, shape (len(seeds),).
    """
    environments = [PortfolioEnv(config) for _ in seeds]
    log_growth = np.zeros(len(seeds))
    observations = np.stack(
        [env.reset(seed=seed)[0] for env, seed in zip(environments, seeds, strict=True)]
    )
    for _ in range(config.horizon):
        targets = np.clip(policy(observations), 0.0, config.max_risky_fraction)
        for i, (env, target) in enumerate(zip(environments, targets, strict=True)):
            observations[i], reward, _, _, _ = env.step(np.array([target]))
            log_growth[i] += reward
    return log_growth


def growth_gap(agent: FloatArray, band: FloatArray) -> GrowthGap:
    """Compare paired terminal log growth of a policy and the exact band.

    Args:
        agent: Terminal log growth of the policy, one per path.
        band: Terminal log growth of the exact band on the same paths.

    Returns:
        Means and the paired 95% interval of band minus policy, in basis points.
    """
    gap = 10_000 * (band - agent)
    return GrowthGap(
        agent_log_growth=float(agent.mean()),
        band_log_growth=float(band.mean()),
        gap_bp=float(gap.mean()),
        ci95_half_width_bp=float(1.96 * gap.std(ddof=1) / math.sqrt(len(gap))),
    )
