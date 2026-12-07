import csv
from pathlib import Path

import numpy as np

from tp_final_rl.fixed_fraction import BASIS_POINTS, SWEEP_CONFIG
from tp_final_rl.report_figures import closed_form_gap_bp, plot_fixed_fraction_sweep, trades


def test_gap_is_zero_at_merton_and_matches_the_parabola() -> None:
    fractions = np.array([0.25, 0.5, 0.575])

    gap = closed_form_gap_bp(fractions)

    # 0.25 away costs sigma^2 / 2 * 0.25^2 = 12.5 bp a year; 0.075 away costs 1.125 bp.
    np.testing.assert_allclose(gap, [-12.5, 0.0, -1.125], atol=1e-12)


def test_exact_band_policy_trades_only_outside_the_band() -> None:
    fractions = np.array([0.30, 0.45, 0.50, 0.55, 0.80])
    lower, upper = 0.43, 0.57

    traded = trades(fractions, np.clip(fractions, lower, upper))

    np.testing.assert_allclose(traded, [13.0, 0.0, 0.0, 0.0, -23.0], atol=1e-12)


def test_sweep_figure_is_written_from_a_summary_file(tmp_path: Path) -> None:
    config = SWEEP_CONFIG
    fractions = np.linspace(0.0, 2.0, 41)
    growth = config.r + fractions * (config.mu - config.r) - fractions**2 * config.sigma**2 / 2
    reference = growth[np.argmin(np.abs(fractions - config.merton_fraction))]
    summary = tmp_path / "summary.csv"
    with summary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "risky_fraction",
                "on_coarse_grid",
                "mean_log_growth",
                "minus_reference_bp",
                "minus_reference_ci95_half_width_bp",
            ]
        )
        for fraction, value in zip(fractions, growth, strict=True):
            writer.writerow([fraction, 1, value, BASIS_POINTS * (value - reference), 0.01])
    figure = tmp_path / "sweep.pdf"

    plot_fixed_fraction_sweep(summary, figure)

    assert figure.read_bytes().startswith(b"%PDF")
