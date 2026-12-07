"""Plan with a market model estimated from observed returns.

A model-based agent that does not know the risky drift and volatility: it estimates
both from a sample of risky returns, solves the no-trade band of the estimated market
by dynamic programming, and trades with that band in the true market. The experiment
measures how many observed steps the band needs to approach the exact one.
"""

import argparse
import csv
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from torch.utils.tensorboard import SummaryWriter

from tp_final_rl.dp import solve_band
from tp_final_rl.env import MONTHLY_TEN_YEARS, PortfolioConfig

_GRID_SIZE = 801


@dataclass(frozen=True, slots=True)
class PlanningResult:
    """Outcome of planning with one estimated model.

    Attributes:
        sample_steps: Observed risky returns used for the estimate.
        mu: Estimated annual drift.
        sigma: Estimated annualized volatility.
        lower: Lower band edge at the first step under the estimated model.
        upper: Upper band edge at the first step under the estimated model.
        value_loss: Expected log growth lost over the episode against the exact band,
            starting from the true Merton fraction.
    """

    sample_steps: int
    mu: float
    sigma: float
    lower: float
    upper: float
    value_loss: float


def estimate_market(log_returns: np.ndarray, dt: float) -> tuple[float, float]:
    """Return the maximum-likelihood annual drift and volatility of a GBM.

    Args:
        log_returns: Risky log growth per step, shape (n,) with n at least 2.
        dt: Years per step.

    Returns:
        Estimated ``mu`` and ``sigma``. The log growth per step has mean
        ``(mu - sigma**2 / 2) * dt`` and variance ``sigma**2 * dt``.
    """
    sigma = float(np.std(log_returns) / math.sqrt(dt))
    mu = float(np.mean(log_returns) / dt + sigma**2 / 2)
    return mu, sigma


def plan_with_sample(config: PortfolioConfig, sample_steps: int, seed: int) -> PlanningResult:
    """Estimate the market from a fresh sample, plan with it, and score the plan.

    Args:
        config: True market, horizon, cost, and largest target fraction.
        sample_steps: Risky returns observed before planning.
        seed: Seed of the observed sample.

    Returns:
        The estimate, its band at the first step, and its exact loss in the true market.
    """
    rng = np.random.default_rng(seed)
    log_returns = (config.mu - config.sigma**2 / 2) * config.dt + config.sigma * math.sqrt(
        config.dt
    ) * rng.standard_normal(sample_steps)
    mu, sigma = estimate_market(log_returns, config.dt)
    planned = solve_band(replace(config, mu=mu, sigma=sigma), _GRID_SIZE)
    exact = solve_band(config, _GRID_SIZE)
    followed = solve_band(config, _GRID_SIZE, fixed_band=(planned.lower, planned.upper))
    start = config.merton_fraction
    value_loss = float(exact.value(0, start) - followed.value(0, start))
    return PlanningResult(
        sample_steps, mu, sigma, float(planned.lower[0]), float(planned.upper[0]), value_loss
    )


def main() -> None:
    """Sweep the sample size and record each replication and the per-size summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cost", type=float, default=0.005, help="proportional cost per side")
    parser.add_argument(
        "--sample-steps",
        type=int,
        nargs="+",
        default=[120, 1_200, 12_000, 120_000, 1_200_000],
        help="observed monthly returns per estimate",
    )
    parser.add_argument("--replications", type=int, default=200, help="estimates per sample size")
    parser.add_argument("--workers", type=int, default=8, help="parallel processes")
    parser.add_argument("--seed", type=int, default=20_261_205, help="seed of all samples")
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory for the run")
    args = parser.parse_args()
    directory: Path = args.output_dir
    if directory.exists():
        parser.error(f"output directory already exists: {directory}")
    config = replace(MONTHLY_TEN_YEARS, cost=args.cost)
    directory.mkdir(parents=True)

    exact = solve_band(config, _GRID_SIZE)
    seeds = np.random.SeedSequence(args.seed).generate_state(
        len(args.sample_steps) * args.replications
    )
    sizes = np.repeat(args.sample_steps, args.replications)
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(
            pool.map(
                plan_with_sample,
                [config] * len(sizes),
                sizes.tolist(),
                seeds.tolist(),
                chunksize=8,
            )
        )

    fields = list(PlanningResult.__slots__)
    with (directory / "replications.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows([getattr(result, field) for field in fields] for result in results)

    with SummaryWriter(log_dir=str(directory / "tensorboard")) as board:
        for size in args.sample_steps:
            group = [result for result in results if result.sample_steps == size]
            summary = {
                "lower_edge_mae": np.mean([abs(r.lower - exact.lower[0]) for r in group]),
                "upper_edge_mae": np.mean([abs(r.upper - exact.upper[0]) for r in group]),
                "mu_mae": np.mean([abs(r.mu - config.mu) for r in group]),
                "value_loss_mean": np.mean([r.value_loss for r in group]),
                "value_loss_median": np.median([r.value_loss for r in group]),
            }
            for name, value in summary.items():
                board.add_scalar(f"learned_model/{name}", float(value), size)
            print(size, {name: round(float(value), 5) for name, value in summary.items()})


if __name__ == "__main__":
    main()
