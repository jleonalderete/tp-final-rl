"""Report figures drawn from saved run outputs.

Each figure reads the files a sweep wrote under ``runs/`` and writes one vector PDF into
``report/figures/``. Nothing is simulated or trained here.

Run from the repository root::

    uv run python -m tp_final_rl.report_figures --runs-dir runs --output-dir report/figures
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from numpy.typing import NDArray

from tp_final_rl.fixed_fraction import BASIS_POINTS, SWEEP_CONFIG, ZOOM_WINDOW

FloatArray = NDArray[np.float64]

SWEEP_RUN = "2026-12-06_fixed_fraction_sweep"
CONSTANT_RATE_RUN = "2026-12-06_band_ppo_costs"
DECAYING_RATE_RUN = "2026-12-06_band_ppo_costs_lr_decay"
TD3_RUN = "2026-12-06_td3_cost_comparison"
DISCRETE_RUN = "2026-12-06_discrete_value_agents"

PPO_COSTS = (0.0, 0.001, 0.0025, 0.005, 0.01)
POLICY_COSTS = (0.005, 0.01)
UNTRAINED_BAND_ERROR = 0.29
"""Band error of the PPO policy before any update, as recorded in the experiment log."""

_INK = "#191919"
_MUTED = "#666666"
_BLUE = "#257de0"
_ORANGE = "#f47230"
_PERCENTAGE_POINTS = 100


def closed_form_gap_bp(fractions: FloatArray) -> FloatArray:
    """Return continuous-time annual log growth minus its value at Merton's fraction.

    Args:
        fractions: Risky fractions held, any shape.

    Returns:
        ``-(a - merton)**2 * sigma**2 / 2`` in basis points, with the shape of ``fractions``.
    """
    config = SWEEP_CONFIG
    return -BASIS_POINTS * (fractions - config.merton_fraction) ** 2 * config.sigma**2 / 2


def trades(fractions: FloatArray, targets: FloatArray) -> FloatArray:
    """Return how far a policy trades from each fraction, in percentage points.

    Args:
        fractions: Risky fractions before trading, shape (n,).
        targets: The policy's target at each fraction, shape (n,).

    Returns:
        ``targets - fractions`` in percentage points: positive buys, zero holds.
    """
    return _PERCENTAGE_POINTS * (targets - fractions)


def _read_columns(path: Path) -> dict[str, FloatArray]:
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return {name: np.array([float(row[name]) for row in rows]) for name in rows[0]}


def _cost_label(cost: float) -> str:
    return "sin costos" if cost == 0 else f"$c$ = {_PERCENTAGE_POINTS * cost:g} %"


def _clean(axis: Axes) -> None:
    axis.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(labelsize=7, colors=_MUTED)


def plot_fixed_fraction_sweep(summary: Path, path: Path) -> None:
    """Draw the fixed-fraction sweep: the whole curve and the paired gaps near Merton.

    The theoretical curve is evaluated on a dense grid, so it stays smooth between the
    simulated fractions.

    Args:
        summary: The sweep's ``summary.csv``.
        path: PDF to write.
    """
    table = _read_columns(summary)
    fractions = table["risky_fraction"]
    coarse = table["on_coarse_grid"] == 1
    figure = Figure(figsize=(7.0, 2.1), layout="constrained")
    full, near = figure.subplots(1, 2)

    dense = np.linspace(fractions.min(), fractions.max(), 801)
    rate = SWEEP_CONFIG.r + dense * (SWEEP_CONFIG.mu - SWEEP_CONFIG.r)
    full.plot(
        dense,
        rate - dense**2 * SWEEP_CONFIG.sigma**2 / 2,
        color=_INK,
        linewidth=1,
        label="Teoría (tiempo continuo)",
    )
    full.plot(
        fractions[coarse],
        table["mean_log_growth"][coarse],
        "o",
        color=_BLUE,
        markersize=2.5,
        label="Simulación",
    )
    full.axhline(SWEEP_CONFIG.r, color=_MUTED, linewidth=0.7, linestyle=":")
    full.annotate(
        "activo seguro",
        (1.98, SWEEP_CONFIG.r),
        textcoords="offset points",
        xytext=(0, 3),
        ha="right",
        fontsize=7,
        color=_MUTED,
    )
    full.set_ylabel("Crecimiento logarítmico anual", fontsize=8)
    full.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))

    inside = (fractions >= ZOOM_WINDOW[0]) & (fractions <= ZOOM_WINDOW[1])
    dense_near = np.linspace(*ZOOM_WINDOW, 401)
    near.plot(dense_near, closed_form_gap_bp(dense_near), color=_INK, linewidth=1)
    near.errorbar(
        fractions[inside],
        table["minus_reference_bp"][inside],
        yerr=table["minus_reference_ci95_half_width_bp"][inside],
        fmt="o",
        markersize=2.5,
        capsize=1.5,
        linewidth=0.8,
        color=_BLUE,
    )
    near.set_ylabel("Diferencia contra 50 % (pb)", fontsize=8)
    near.set_xticks(np.linspace(*ZOOM_WINDOW, 5))

    for axis in (full, near):
        axis.axvline(SWEEP_CONFIG.merton_fraction, color=_MUTED, linewidth=0.7, linestyle="--")
        axis.set_xlabel("Fracción en el activo riesgoso", fontsize=8)
        axis.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        _clean(axis)
    full.legend(frameon=False, fontsize=7, loc="lower left")
    figure.savefig(path, metadata={"CreationDate": None})


def plot_ppo_band_error(constant_run: Path, decaying_run: Path, path: Path) -> None:
    """Draw PPO's band error during training, per cost, for both learning-rate schedules.

    Args:
        constant_run: Sweep directory trained with a constant learning rate.
        decaying_run: Sweep directory trained with a linearly decaying learning rate.
        path: PDF to write.
    """
    figure = Figure(figsize=(7.0, 2.0), layout="constrained")
    axes = figure.subplots(1, len(PPO_COSTS), sharey=True)
    schedules = (
        (constant_run, _ORANGE, "Tasa constante"),
        (decaying_run, _BLUE, "Tasa decreciente"),
    )
    for axis, cost in zip(axes, PPO_COSTS, strict=True):
        for run, color, label in schedules:
            for index, metrics in enumerate(sorted(run.glob(f"cost_{cost:g}/seed_*/metrics.csv"))):
                table = _read_columns(metrics)
                axis.plot(
                    table["steps"] / 1e6,
                    table["band_error"],
                    color=color,
                    linewidth=0.9,
                    label=label if index == 0 else None,
                )
        axis.axhline(UNTRAINED_BAND_ERROR, color=_MUTED, linewidth=0.7, linestyle=":")
        axis.set_yscale("log")
        axis.set_title(_cost_label(cost), fontsize=8)
        axis.set_xlabel("Millones de pasos", fontsize=8)
        _clean(axis)
    axes[0].set_ylabel("Error de banda", fontsize=8)
    axes[0].set_yticks([0.02, 0.05, 0.1, 0.29, 1.0], ["0.02", "0.05", "0.1", "0.29", "1"])
    axes[0].minorticks_off()
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, frameon=False, fontsize=7, loc="outside lower center", ncols=2)
    figure.savefig(path, metadata={"CreationDate": None})


def _ppo_policies(run: Path, cost: float) -> list[tuple[FloatArray, FloatArray]]:
    policies = []
    for file in sorted(run.glob(f"cost_{cost:g}/seed_*/policy.npz")):
        saved = np.load(file)
        policies.append((saved["fractions"], saved["targets"][0]))
    return policies


def _td3_policies(run: Path, cost: float) -> list[tuple[FloatArray, FloatArray]]:
    policies = []
    for file in sorted(run.glob(f"cost_{round(cost * BASIS_POINTS)}bp_seed_*/policy_grid.csv")):
        table = _read_columns(file)
        first = table["step"] == 0
        policies.append((table["fraction"][first], table["td3_target"][first]))
    return policies


def _dqn_policies(run: Path, cost: float) -> list[tuple[FloatArray, FloatArray]]:
    policies = []
    pattern = f"relative_dqn/cost_{round(cost * BASIS_POINTS)}bp_seed_*/policy.npz"
    for file in sorted(run.glob(pattern)):
        targets = np.load(file)["targets"][0]
        policies.append((np.linspace(0, 2, targets.size), targets))
    return policies


def plot_learned_trades(ppo_run: Path, td3_run: Path, discrete_run: Path, path: Path) -> None:
    """Draw how much each trained policy trades at the first step, against the exact band.

    One row per cost and one column per algorithm, one line per seed. The exact policy
    trades nothing inside the band and back to the nearest edge outside it.

    Args:
        ppo_run: PPO sweep with the decaying learning rate.
        td3_run: TD3 sweep.
        discrete_run: DQN and QR-DQN sweep; only DQN with relative actions is drawn.
        path: PDF to write.
    """
    columns = (
        ("PPO, 5 M de pasos", lambda cost: _ppo_policies(ppo_run, cost)),
        ("TD3, 500 mil decisiones", lambda cost: _td3_policies(td3_run, cost)),
        ("DQN relativo, 500 mil decisiones", lambda cost: _dqn_policies(discrete_run, cost)),
    )
    window = (0.2, 0.9)
    figure = Figure(figsize=(7.0, 2.7), layout="constrained")
    axes = figure.subplots(len(POLICY_COSTS), len(columns), sharex=True, sharey=True)
    for row, cost in enumerate(POLICY_COSTS):
        exact = np.load(
            next(ppo_run.glob(f"cost_{cost:g}/seed_*/policy.npz")),
        )
        lower, upper = float(exact["exact_lower"][0]), float(exact["exact_upper"][0])
        dense = np.linspace(*window, 281)
        for column, (title, load) in enumerate(columns):
            axis = axes[row, column]
            axis.axvspan(lower, upper, color="#efefef", linewidth=0)
            axis.plot(
                dense,
                trades(dense, np.clip(dense, lower, upper)),
                color=_INK,
                linewidth=1,
                label="Banda exacta",
            )
            for index, (fractions, targets) in enumerate(load(cost)):
                shown = (fractions >= window[0]) & (fractions <= window[1])
                axis.plot(
                    fractions[shown],
                    trades(fractions[shown], targets[shown]),
                    color=_BLUE,
                    linewidth=0.9,
                    label="Agente (una línea por semilla)" if index == 0 else None,
                )
            axis.set(xlim=window, ylim=(-35, 35))
            axis.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
            _clean(axis)
            if row == 0:
                axis.set_title(title, fontsize=8)
            else:
                axis.set_xlabel("Fracción riesgosa antes de operar", fontsize=8)
        axes[row, 0].set_ylabel(f"{_cost_label(cost)}\nOperación (pp)", fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, frameon=False, fontsize=7, loc="outside lower center", ncols=2)
    figure.savefig(path, metadata={"CreationDate": None})


def main() -> None:
    """Write every report figure from the run directories."""
    parser = argparse.ArgumentParser(description="Draw the report figures from saved runs.")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--output-dir", type=Path, default=Path("report/figures"))
    args = parser.parse_args()
    runs: Path = args.runs_dir
    output: Path = args.output_dir
    output.mkdir(parents=True, exist_ok=True)

    plot_fixed_fraction_sweep(runs / SWEEP_RUN / "summary.csv", output / "fixed_fraction_sweep.pdf")
    plot_ppo_band_error(
        runs / CONSTANT_RATE_RUN, runs / DECAYING_RATE_RUN, output / "ppo_band_error.pdf"
    )
    plot_learned_trades(
        runs / DECAYING_RATE_RUN,
        runs / TD3_RUN,
        runs / DISCRETE_RUN,
        output / "learned_trades.pdf",
    )


if __name__ == "__main__":
    main()
