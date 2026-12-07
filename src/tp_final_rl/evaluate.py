"""Evaluate fixed allocations in the cost-free daily portfolio environment."""

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import NormalDist

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from numpy.polynomial.hermite import hermgauss

from tp_final_rl.env import FloatArray, PortfolioConfig, PortfolioEnv

CONFIDENCE_MULTIPLIER = NormalDist().inv_cdf(0.975)


@dataclass(frozen=True, slots=True)
class _Statistics:
    mean: FloatArray
    margin: FloatArray
    gap: FloatArray
    gap_margin: FloatArray


def _merton_fraction(config: PortfolioConfig) -> float:
    if config.sigma == 0:
        raise ValueError("The Merton benchmark requires positive volatility")
    return min(1.0, max(0.0, (config.mu - config.r) / config.sigma**2))


def _fraction_grid(points: int, merton: float) -> FloatArray:
    fractions = np.linspace(0.0, 1.0, points)
    matching = np.isclose(fractions, merton, rtol=0.0, atol=1e-12)
    if np.any(matching):
        fractions[matching] = merton
        # Retain an exact endpoint if Merton is strictly inside the interval.
        return np.unique(np.append(fractions, [0.0, 1.0]))
    return np.sort(np.append(fractions, merton))


def _episode_returns(
    config: PortfolioConfig, fractions: FloatArray, episodes: int, seed: int
) -> FloatArray:
    env = PortfolioEnv(config)
    returns = np.empty((episodes, fractions.size))
    risky_growth = np.empty((config.horizon, 1))
    safe_growth = np.empty_like(risky_growth)
    action = np.array([1.0])
    safe_fractions = 1 - fractions

    try:
        for episode in range(episodes):
            env.reset(seed=seed if episode == 0 else None)
            for day in range(config.horizon):
                _, _, _, _, info = env.step(action)
                risky_growth[day, 0] = info["risky_growth"]
                safe_growth[day, 0] = info["safe_growth"]
            # Market shocks are exogenous. Rebalancing each day makes the fixed-target
            # policy's growth a weighted sum of that day's two realized growth factors.
            returns[episode] = np.log(risky_growth * fractions + safe_growth * safe_fractions).sum(
                axis=0
            )
    finally:
        env.close()
    return returns


def _daily_reference(
    config: PortfolioConfig, fractions: FloatArray, merton: float
) -> tuple[float, FloatArray]:
    nodes, weights = hermgauss(64)
    weights /= math.sqrt(math.pi)
    relative_log_growth = (
        config.mu - config.r - config.sigma**2 / 2
    ) * config.dt + config.sigma * math.sqrt(2 * config.dt) * nodes
    relative_returns = np.expm1(relative_log_growth)

    # For lognormal relative growth, the exact derivative signs at the endpoints
    # are the signs of mu - r and mu - r - sigma**2, respectively.
    optimum = merton
    if 0 < merton < 1:
        low, high = 0.0, 1.0
        for _ in range(48):
            mid = (low + high) / 2
            derivative = weights @ (relative_returns / (1 + mid * relative_returns))
            if derivative > 0:
                low = mid
            else:
                high = mid
        optimum = (low + high) / 2

    expected_returns = np.empty(fractions.shape, dtype=np.float64)
    # Checkpoint evaluation can supply a target for every day of every episode.
    chunk_size = 8_192
    for start in range(0, fractions.size, chunk_size):
        chunk = slice(start, start + chunk_size)
        relative_log_returns = np.log1p(relative_returns[:, None] * fractions[chunk])
        expected_returns[chunk] = config.horizon * (
            config.r * config.dt + weights @ relative_log_returns
        )
    return optimum, expected_returns


def _summarize(returns: FloatArray, merton_index: int) -> _Statistics:
    gaps = returns[:, [merton_index]] - returns
    multiplier = CONFIDENCE_MULTIPLIER / math.sqrt(returns.shape[0])
    return _Statistics(
        mean=returns.mean(axis=0),
        margin=multiplier * returns.std(axis=0, ddof=1),
        gap=gaps.mean(axis=0),
        gap_margin=multiplier * gaps.std(axis=0, ddof=1),
    )


def _write_summary(
    path: Path, fractions: FloatArray, stats: _Statistics, expected_returns: FloatArray
) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "risky_fraction",
                "mean_log_growth",
                "mean_ci95_half_width",
                "merton_minus_policy_mean",
                "paired_ci95_half_width",
                "daily_model_expected_log_growth",
            ]
        )
        writer.writerows(
            zip(
                fractions,
                stats.mean,
                stats.margin,
                stats.gap,
                stats.gap_margin,
                expected_returns,
                strict=True,
            )
        )


def _plot(
    path: Path,
    fractions: FloatArray,
    stats: _Statistics,
    expected_returns: FloatArray,
    merton_index: int,
    daily_optimum: float,
) -> None:
    figure = Figure(figsize=(7.4, 6.3), layout="constrained")
    upper = figure.add_subplot(2, 1, 1)
    lower = figure.add_subplot(2, 1, 2, sharex=upper)
    merton = float(fractions[merton_index])
    same_optimum = math.isclose(merton, daily_optimum, abs_tol=1e-8)
    reference = "Merton y óptimo diario" if same_optimum else "Merton"

    figure.suptitle("Asignación de cartera sin costos")
    upper.plot(fractions, stats.mean, color="#145b94", label="Media simulada (IC 95 %)")
    upper.fill_between(
        fractions, stats.mean - stats.margin, stats.mean + stats.margin, color="#145b94", alpha=0.17
    )
    upper.plot(
        fractions, expected_returns, ":", color="#253645", label="Esperanza del modelo diario"
    )
    upper.set_ylabel("Crecimiento logarítmico anual")
    upper.yaxis.set_major_formatter(PercentFormatter(1.0))
    upper.tick_params(labelbottom=False)

    gap_bp = stats.gap * 10_000
    margin_bp = stats.gap_margin * 10_000
    lower.plot(fractions, gap_bp, color="#9a491b", label="Brecha simulada (IC 95 %)")
    lower.fill_between(
        fractions, gap_bp - margin_bp, gap_bp + margin_bp, color="#9a491b", alpha=0.17
    )
    expected_gap_bp = (expected_returns[merton_index] - expected_returns) * 10_000
    lower.plot(fractions, expected_gap_bp, ":", color="#253645", label="Brecha esperada")
    lower.axhline(0, color="#6a7178", linewidth=0.7)
    lower.set(
        xlabel="Fracción en el activo riesgoso", ylabel="Merton menos política (pb)", xlim=(0, 1)
    )
    lower.xaxis.set_major_formatter(PercentFormatter(1.0))

    for axis in (upper, lower):
        axis.axvline(merton, color="#6a7178", linestyle="--", linewidth=1, label=reference)
        if not same_optimum:
            axis.axvline(daily_optimum, color="#54735b", linestyle="-.", label="Óptimo diario")
        axis.grid(axis="y", alpha=0.23)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(
            loc="lower center" if axis is upper else "upper center",
            framealpha=1,
            edgecolor="none",
            fontsize=8,
        )

    figure.savefig(path, metadata={"CreationDate": None})


def main() -> None:
    """Run and save the reproducible frictionless benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=10_000, help="number of simulated years")
    parser.add_argument(
        "--grid-points", type=int, default=41, help="resolution before adding Merton"
    )
    parser.add_argument("--seed", type=int, default=42, help="seed for the shared market paths")
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="new directory for the results"
    )
    args = parser.parse_args()
    if args.episodes < 2 or args.grid_points < 2 or args.seed < 0:
        parser.error("episodes and grid points must be at least 2, and seed must be nonnegative")
    directory: Path = args.output_dir
    if directory.exists():
        parser.error(f"output directory already exists: {directory}")

    config = PortfolioConfig()
    merton = _merton_fraction(config)
    fractions = _fraction_grid(args.grid_points, merton)
    merton_index = int(np.searchsorted(fractions, merton))
    daily_optimum, expected_returns = _daily_reference(config, fractions, merton)
    returns = _episode_returns(config, fractions, args.episodes, args.seed)
    stats = _summarize(returns, merton_index)
    metadata = {
        "environment": asdict(config),
        "episodes": args.episodes,
        "grid_points": args.grid_points,
        "seed": args.seed,
        "merton_fraction": merton,
        "daily_optimal_fraction": daily_optimum,
        "best_sample_fraction": float(fractions[stats.mean.argmax()]),
    }

    directory.mkdir(parents=True)
    (directory / "config.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(directory / "returns.npz", fractions=fractions, episode_returns=returns)
    _write_summary(directory / "summary.csv", fractions, stats, expected_returns)
    _plot(
        directory / "merton_baseline.pdf",
        fractions,
        stats,
        expected_returns,
        merton_index,
        daily_optimum,
    )


if __name__ == "__main__":
    main()
