"""Sweep fixed risky fractions, leverage included, in the cost-free daily market.

Each fraction is held by rebalancing to it at every step, which is free without costs.
All fractions are evaluated on the same simulated paths, so their differences are paired
and far more precise than the means themselves. The simulation runs in parallel with
numba; per-episode results are reduced to sums inside the kernel, so memory does not grow
with the number of episodes.
"""

import argparse
import csv
import functools
import json
import math
import operator
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import NormalDist

import numba
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from numba.typed.typedlist import List
from numpy.typing import NDArray

from tp_final_rl.dp import solve_band
from tp_final_rl.env import FloatArray, PortfolioConfig

SWEEP_CONFIG = replace(PortfolioConfig(), max_risky_fraction=2.0)
"""Default daily market with borrowing allowed up to twice wealth."""

CONFIDENCE_MULTIPLIER = NormalDist().inv_cdf(0.975)
"""Normal quantile for two-sided 95% intervals."""

EPISODES_PER_CHUNK = 10_000
"""Episodes simulated from one seed stream; results do not depend on the thread count."""

FINE_WINDOW = (0.45, 0.55)
"""Fractions around Merton's 50% where the grid is refined."""

FINE_STEP = 0.005
"""Grid spacing inside ``FINE_WINDOW``."""

FIT_WINDOW = (0.40, 0.60)
"""Fractions used to fit a parabola to the mean log growth and locate its peak."""

ZOOM_WINDOW = (0.40, 0.60)
"""Fractions shown in the figure's panel of paired differences."""

BASIS_POINTS = 10_000
"""Basis points per unit of log growth."""


@numba.njit(cache=True)
def add_episode_log_growth(
    shocks: FloatArray,
    fractions: FloatArray,
    drift: float,
    volatility: float,
    safe_growth: float,
    log_growth: FloatArray,
) -> None:
    """Add one episode's log wealth growth for every fixed fraction, in place.

    The step's risky growth is ``exp(drift + volatility * shock)``, and a portfolio
    rebalanced to fraction ``a`` grows by ``a * risky + (1 - a) * safe``; fractions above
    one borrow at the safe rate. The arithmetic follows ``PortfolioEnv.step`` operation by
    operation, so both agree to rounding.

    Args:
        shocks: Standard normal shocks, one per step, shape (horizon,).
        fractions: Risky fractions held, shape (n,).
        drift: Log drift per step, ``(mu - sigma**2 / 2) * dt``.
        volatility: Log volatility per step, ``sigma * sqrt(dt)``.
        safe_growth: Safe growth factor per step, ``exp(r * dt)``.
        log_growth: Accumulator that receives the episode's log growth, shape (n,).
    """
    for shock in shocks:
        risky_growth = math.exp(drift + volatility * shock)
        for index in range(fractions.size):
            target = fractions[index]
            log_growth[index] += math.log(target * risky_growth + (1 - target) * safe_growth)


@numba.njit(parallel=True, cache=True)
def _simulate_chunks(
    generators: Sequence[np.random.Generator],
    chunk_episodes: NDArray[np.int64],
    horizon: int,
    fractions: FloatArray,
    reference_index: int,
    drift: float,
    volatility: float,
    safe_growth: float,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Simulate every chunk and return per-chunk sums, each with shape (chunks, n)."""
    chunks = chunk_episodes.size
    sums = np.zeros((chunks, fractions.size))
    sum_squares = np.zeros((chunks, fractions.size))
    difference_sums = np.zeros((chunks, fractions.size))
    difference_sum_squares = np.zeros((chunks, fractions.size))
    for chunk in numba.prange(chunks):
        # prange indices are unsigned; the explicit cast avoids numba's unsafe-cast warning.
        generator = generators[np.int64(chunk)]  # pyright: ignore[reportArgumentType, reportCallIssue]
        shocks = np.empty(horizon)
        log_growth = np.empty(fractions.size)
        for _ in range(chunk_episodes[chunk]):
            for step in range(horizon):
                shocks[step] = generator.standard_normal()
            log_growth[:] = 0.0
            add_episode_log_growth(shocks, fractions, drift, volatility, safe_growth, log_growth)
            difference = log_growth - log_growth[reference_index]
            sums[chunk] += log_growth
            sum_squares[chunk] += log_growth**2
            difference_sums[chunk] += difference
            difference_sum_squares[chunk] += difference**2
    return sums, sum_squares, difference_sums, difference_sum_squares


@dataclass(frozen=True, slots=True)
class Moments:
    """Sums over episodes of each fraction's log growth and its paired difference.

    Sums are additive, so moments from different seeds pool by adding them.

    Attributes:
        episodes: Number of episodes summed.
        log_growth: Sum of log growth over the episode, shape (n,).
        log_growth_squares: Sum of squared log growth, shape (n,).
        difference: Sum of log growth minus the reference fraction's, shape (n,).
        difference_squares: Sum of squared paired differences, shape (n,).
    """

    episodes: int
    log_growth: FloatArray
    log_growth_squares: FloatArray
    difference: FloatArray
    difference_squares: FloatArray

    def __add__(self, other: Moments) -> Moments:
        """Pool two sets of moments over disjoint episodes."""
        return Moments(
            self.episodes + other.episodes,
            self.log_growth + other.log_growth,
            self.log_growth_squares + other.log_growth_squares,
            self.difference + other.difference,
            self.difference_squares + other.difference_squares,
        )


@dataclass(frozen=True, slots=True)
class Estimates:
    """Sample means with 95% interval half-widths, all with shape (n,).

    Attributes:
        mean: Mean log growth over the episode.
        margin: Half-width of the mean's 95% interval.
        difference: Mean log growth minus the reference fraction's on the same paths.
        difference_margin: Half-width of the paired difference's 95% interval.
    """

    mean: FloatArray
    margin: FloatArray
    difference: FloatArray
    difference_margin: FloatArray


def simulate(
    config: PortfolioConfig,
    fractions: FloatArray,
    reference_index: int,
    episodes: int,
    seed: int,
) -> Moments:
    """Simulate episodes of every fixed fraction on shared paths.

    Episodes are split into chunks of ``EPISODES_PER_CHUNK``, each with its own generator
    spawned from ``numpy.random.SeedSequence(seed)``, so the result depends on ``seed`` and
    ``episodes`` but not on the number of threads.

    Args:
        config: Market and horizon; costs and the initial state are ignored.
        fractions: Risky fractions held, shape (n,). They must not allow ruin.
        reference_index: Index of the fraction that paired differences are taken against.
        episodes: Number of simulated episodes.
        seed: Nonnegative seed of the market paths.

    Returns:
        Sums of log growth and paired differences over all episodes.
    """
    chunks = math.ceil(episodes / EPISODES_PER_CHUNK)
    generators: Sequence[np.random.Generator] = List(
        np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(chunks)
    )
    chunk_episodes = np.full(chunks, EPISODES_PER_CHUNK, dtype=np.int64)
    chunk_episodes[-1] = episodes - EPISODES_PER_CHUNK * (chunks - 1)
    sums = _simulate_chunks(
        generators,
        chunk_episodes,
        config.horizon,
        np.ascontiguousarray(fractions, dtype=np.float64),
        reference_index,
        (config.mu - config.sigma**2 / 2) * config.dt,
        config.sigma * math.sqrt(config.dt),
        math.exp(config.r * config.dt),
    )
    return Moments(episodes, *(total.sum(axis=0) for total in sums))


def estimate(moments: Moments) -> Estimates:
    """Return means and normal 95% intervals from summed moments.

    Args:
        moments: Sums over at least two episodes.

    Returns:
        Means of log growth and paired differences with their interval half-widths.
    """
    count = moments.episodes

    def mean_and_margin(total: FloatArray, squares: FloatArray) -> tuple[FloatArray, FloatArray]:
        mean = total / count
        variance = np.maximum(squares - count * mean**2, 0.0) / (count - 1)
        return mean, CONFIDENCE_MULTIPLIER * np.sqrt(variance / count)

    mean, margin = mean_and_margin(moments.log_growth, moments.log_growth_squares)
    difference, difference_margin = mean_and_margin(moments.difference, moments.difference_squares)
    return Estimates(mean, margin, difference, difference_margin)


def closed_form_log_growth(config: PortfolioConfig, fractions: FloatArray) -> FloatArray:
    """Return continuous-time expected log growth over the episode for fixed fractions.

    Continuous rebalancing to ``a`` grows log wealth at ``r + a (mu - r) - a**2 sigma**2 / 2``
    per year.

    Args:
        config: Market and horizon.
        fractions: Risky fractions held, any shape.

    Returns:
        Expected log growth over ``horizon * dt`` years, with the shape of ``fractions``.
    """
    rate = config.r + fractions * (config.mu - config.r) - fractions**2 * config.sigma**2 / 2
    return config.horizon * config.dt * rate


def daily_log_growth(config: PortfolioConfig, fractions: FloatArray) -> FloatArray:
    """Return exact expected log growth over the episode of rebalancing at every step.

    Uses the dynamic-programming benchmark without costs: at the last step its
    continuation value is the expected one-step log growth of each target, integrated by
    Gauss-Hermite quadrature, and every step of the episode has the same expectation.

    Args:
        config: Market, horizon, and largest fraction; the cost is set to zero.
        fractions: Risky fractions in ``[0, max_risky_fraction]``, any shape.

    Returns:
        Expected log growth over the episode, with the shape of ``fractions``.
    """
    solution = solve_band(replace(config, cost=0.0))
    one_step = np.interp(fractions, solution.actions, solution.continuation[-1])
    return config.horizon * one_step


def fraction_grid(
    max_fraction: float, step: float, fine_window: tuple[float, float] | None, fine_step: float
) -> FloatArray:
    """Return a regular grid of fractions, optionally refined inside a window.

    Args:
        max_fraction: Largest fraction; the grid starts at zero.
        step: Spacing of the coarse grid.
        fine_window: Lowest and highest fraction of the refined part, or None for none.
        fine_step: Spacing inside ``fine_window``.

    Returns:
        Sorted fractions without duplicates, rounded to 12 decimals so that values such as
        0.575 carry no floating-point residue into the tables.
    """
    grid = np.linspace(0.0, max_fraction, round(max_fraction / step) + 1)
    if fine_window is not None:
        low, high = fine_window
        fine = np.linspace(low, high, round((high - low) / fine_step) + 1)
        grid = np.concatenate([grid, fine])
    return np.unique(grid.round(12))


def parabola_argmax(
    fractions: FloatArray, values: FloatArray, window: tuple[float, float]
) -> float:
    """Fit a parabola to the values inside a window and return the fraction at its peak.

    Args:
        fractions: Risky fractions, shape (n,).
        values: Log growth or paired differences at those fractions, shape (n,).
        window: Lowest and highest fraction included in the least-squares fit.

    Returns:
        The vertex ``-b / (2 c)`` of the fitted ``a + b x + c x**2``.
    """
    inside = (fractions >= window[0]) & (fractions <= window[1])
    _, linear, quadratic = np.polynomial.polynomial.polyfit(fractions[inside], values[inside], 2)
    return float(-linear / (2 * quadratic))


def _write_table(path: Path, header: list[str], rows: list[list[float | int]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def _style(axis: Axes) -> None:
    axis.set_xlabel("Fracción en el activo riesgoso")
    axis.xaxis.set_major_formatter(PercentFormatter(1.0))
    axis.grid(axis="y", alpha=0.23)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(framealpha=1, edgecolor="none", fontsize=8)


def _plot(
    path: Path,
    config: PortfolioConfig,
    fractions: FloatArray,
    pooled: Estimates,
    daily: FloatArray,
    reference_index: int,
) -> None:
    figure = Figure(figsize=(7.4, 7.0), layout="constrained")
    full, near = figure.subplots(2, 1)
    merton = float(fractions[reference_index])

    dense = np.linspace(fractions[0], fractions[-1], 801)
    full.plot(
        dense,
        closed_form_log_growth(config, dense),
        color="#253645",
        linewidth=1,
        label="Teórica continua",
    )
    full.plot(fractions, daily, ":", color="#9a491b", label="Esperanza del modelo diario")
    full.plot(fractions, pooled.mean, color="#145b94", label="Media simulada (IC 95 %)")
    full.fill_between(
        fractions,
        pooled.mean - pooled.margin,
        pooled.mean + pooled.margin,
        color="#145b94",
        alpha=0.25,
    )
    full.set(ylabel="Crecimiento logarítmico anual", xlim=(fractions[0], fractions[-1]))
    full.yaxis.set_major_formatter(PercentFormatter(1.0))

    inside = (fractions >= ZOOM_WINDOW[0]) & (fractions <= ZOOM_WINDOW[1])
    dense_near = np.linspace(*ZOOM_WINDOW, 401)
    closed_form_gap = closed_form_log_growth(config, dense_near) - closed_form_log_growth(
        config, np.array(merton)
    )
    daily_gap = daily - daily[reference_index]
    near.plot(
        dense_near,
        closed_form_gap * BASIS_POINTS,
        color="#253645",
        linewidth=1,
        label="Teórica continua",
    )
    near.plot(
        fractions[inside],
        daily_gap[inside] * BASIS_POINTS,
        ":",
        color="#9a491b",
        label="Modelo diario",
    )
    near.errorbar(
        fractions[inside],
        pooled.difference[inside] * BASIS_POINTS,
        yerr=pooled.difference_margin[inside] * BASIS_POINTS,
        fmt="o",
        markersize=3,
        capsize=2,
        color="#145b94",
        label="Diferencia simulada (IC 95 %)",
    )
    near.set(ylabel="Diferencia contra Merton (pb)", xlim=ZOOM_WINDOW)

    for axis in (full, near):
        axis.axvline(merton, color="#6a7178", linestyle="--", linewidth=1, label="Merton")
        _style(axis)
    figure.savefig(path, metadata={"CreationDate": None})


SUMMARY_HEADER = [
    "risky_fraction",
    "on_coarse_grid",
    "mean_log_growth",
    "mean_ci95_half_width",
    "minus_reference_bp",
    "minus_reference_ci95_half_width_bp",
    "minus_reference_z_score",
    "closed_form_minus_reference_bp",
    "daily_minus_reference_bp",
    "closed_form_inside_ci95",
    "daily_inside_ci95",
    "closed_form_log_growth",
    "daily_log_growth",
]


def _summary_rows(
    config: PortfolioConfig,
    fractions: FloatArray,
    coarse: NDArray[np.bool_],
    pooled: Estimates,
    daily: FloatArray,
    reference_index: int,
) -> list[list[float | int]]:
    """Return one row per fraction with the columns of ``SUMMARY_HEADER``."""
    closed_form = closed_form_log_growth(config, fractions)
    standard_error = pooled.difference_margin / CONFIDENCE_MULTIPLIER
    z_score = np.divide(
        pooled.difference,
        standard_error,
        out=np.zeros_like(standard_error),
        where=standard_error > 0,
    )
    theory_gaps = (closed_form - closed_form[reference_index], daily - daily[reference_index])
    inside_interval = [
        np.abs(gap - pooled.difference) <= pooled.difference_margin for gap in theory_gaps
    ]
    columns = (
        fractions,
        coarse,
        pooled.mean,
        pooled.margin,
        pooled.difference * BASIS_POINTS,
        pooled.difference_margin * BASIS_POINTS,
        z_score,
        *(gap * BASIS_POINTS for gap in theory_gaps),
        *inside_interval,
        closed_form,
        daily,
    )
    return [
        [int(value) if isinstance(value, np.bool_) else float(value) for value in row]
        for row in zip(*columns, strict=True)
    ]


def _seed_rows(
    fractions: FloatArray, seed_estimates: dict[int, Estimates]
) -> list[list[float | int]]:
    """Return one row per seed and fraction with the columns of ``SEED_HEADER``."""
    return [
        [seed, *(float(value) for value in row)]
        for seed, stats in seed_estimates.items()
        for row in zip(
            fractions,
            stats.mean,
            stats.margin,
            stats.difference * BASIS_POINTS,
            stats.difference_margin * BASIS_POINTS,
            strict=True,
        )
    ]


SEED_HEADER = [
    "seed",
    "risky_fraction",
    "mean_log_growth",
    "mean_ci95_half_width",
    "minus_reference_bp",
    "minus_reference_ci95_half_width_bp",
]


def _results(
    config: PortfolioConfig,
    fractions: FloatArray,
    coarse: NDArray[np.bool_],
    seed_estimates: dict[int, Estimates],
    pooled: Estimates,
    daily: FloatArray,
) -> dict[str, object]:
    """Return the best fractions per seed and the parabola estimates of the peak."""

    def best(stats: Estimates, mask: NDArray[np.bool_]) -> float:
        return float(fractions[mask][stats.mean[mask].argmax()])

    every = np.ones_like(coarse)
    merton = config.merton_fraction
    best_coarse = {seed: best(stats, coarse) for seed, stats in seed_estimates.items()}
    best_every = {seed: best(stats, every) for seed, stats in seed_estimates.items()}
    peaks = np.array(
        [parabola_argmax(fractions, stats.mean, FIT_WINDOW) for stats in seed_estimates.values()]
    )
    # Seeds are independent replicas, so their spread gives the peak's standard error
    # without modeling the correlation between fractions that share paths.
    peak_margin = (
        CONFIDENCE_MULTIPLIER * float(peaks.std(ddof=1)) / math.sqrt(peaks.size)
        if peaks.size > 1
        else None
    )
    return {
        "merton_fraction": merton,
        "best_fraction_by_seed_coarse_grid": best_coarse,
        "best_fraction_by_seed_full_grid": best_every,
        "seeds_best_at_merton_coarse_grid": sum(
            math.isclose(value, merton) for value in best_coarse.values()
        ),
        "seeds_best_at_merton_full_grid": sum(
            math.isclose(value, merton) for value in best_every.values()
        ),
        "best_fraction_pooled_coarse_grid": best(pooled, coarse),
        "best_fraction_pooled_full_grid": best(pooled, every),
        "parabola_fit_window": FIT_WINDOW,
        "parabola_peak_pooled": parabola_argmax(fractions, pooled.mean, FIT_WINDOW),
        "parabola_peak_seed_mean": float(peaks.mean()),
        "parabola_peak_seed_ci95_half_width": peak_margin,
        "parabola_peak_daily_model": parabola_argmax(fractions, daily, FIT_WINDOW),
    }


def main() -> None:
    """Run the sweep and save its tables, metadata, results, and figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(20)))
    parser.add_argument("--episodes", type=int, default=5_000_000, help="paths per seed")
    parser.add_argument("--max-fraction", type=float, default=2.0, help="largest risky fraction")
    parser.add_argument("--fraction-step", type=float, default=0.025, help="coarse grid spacing")
    parser.add_argument(
        "--no-fine-grid", action="store_true", help="skip the refined grid around Merton"
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory for the run")
    args = parser.parse_args()
    if args.episodes < 2 or min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("episodes must be at least 2, and seeds nonnegative and distinct")
    directory: Path = args.output_dir
    if directory.exists():
        parser.error(f"output directory already exists: {directory}")

    config = replace(SWEEP_CONFIG, max_risky_fraction=args.max_fraction)
    fine_window = None if args.no_fine_grid else FINE_WINDOW
    fractions = fraction_grid(args.max_fraction, args.fraction_step, fine_window, FINE_STEP)
    coarse = np.isin(fractions, fraction_grid(args.max_fraction, args.fraction_step, None, 0.0))
    reference_index = int(np.argmin(np.abs(fractions - config.merton_fraction)))
    if not math.isclose(fractions[reference_index], config.merton_fraction, abs_tol=1e-12):
        parser.error("the fraction grid must contain Merton's fraction")

    per_seed: dict[int, Moments] = {}
    for seed in args.seeds:
        start = time.perf_counter()
        per_seed[seed] = simulate(config, fractions, reference_index, args.episodes, seed)
        print(f"seed {seed}: {time.perf_counter() - start:.1f} s", flush=True)
    seed_estimates = {seed: estimate(moments) for seed, moments in per_seed.items()}
    pooled = estimate(functools.reduce(operator.add, per_seed.values()))
    daily = daily_log_growth(config, fractions)

    metadata = {
        "environment": asdict(config),
        "seeds": args.seeds,
        "episodes_per_seed": args.episodes,
        "episodes_per_chunk": EPISODES_PER_CHUNK,
        "threads": numba.get_num_threads(),
        "fine_window": fine_window,
        "fine_step": FINE_STEP,
        "fractions": fractions.tolist(),
    }
    results = _results(config, fractions, coarse, seed_estimates, pooled, daily)
    directory.mkdir(parents=True)
    for name, content in (("config.json", metadata), ("results.json", results)):
        (directory / name).write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
    _write_table(
        directory / "summary.csv",
        SUMMARY_HEADER,
        _summary_rows(config, fractions, coarse, pooled, daily, reference_index),
    )
    _write_table(directory / "per_seed.csv", SEED_HEADER, _seed_rows(fractions, seed_estimates))
    _plot(directory / "fixed_fraction_sweep.pdf", config, fractions, pooled, daily, reference_index)


if __name__ == "__main__":
    main()
