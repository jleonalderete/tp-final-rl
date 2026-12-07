# Experiment log

Chronological record of runs. It's the source for the report's Development section and
diagnostic case study: every result that appears in the report needs an entry here.

- One entry per run or sweep that teaches something, failed ones included. New entries go at
  the end.
- The entry title is the run's directory name under `runs/`.
- Run from a clean commit and record its short hash and PR, so the run can be reproduced and
  cited in the report. [`CONTRIBUTING.md`](../CONTRIBUTING.md#experiments) explains how to
  recover a branch commit after the squash merge.

Template:

```markdown
### YYYY-MM-DD_<description>

- **Author:**
- **Commit:** short hash (PR #N)
- **Goal:** the question the run answers or the hypothesis it tests.
- **Configuration:** algorithm, hyperparameters, environment parameters, seeds.
- **Result:** concrete metrics and paths to figures.
- **Conclusion:** what we learned and the next step.
```

## Runs

### 2026-12-06_fixed_fraction_sweep

- **Author:** Project team.
- **Commit:** `6da6cd4` ([PR #8](https://github.com/jleonalderete/tp-final-rl/pull/8)).
- **Goal:** Measure by simulation the mean annual log growth of holding a fixed risky fraction,
  leveraged ones included, with enough sample to separate Merton's 50% from its neighbors.
- **Configuration:** Default market without costs: `mu = 0.04`, `r = 0.02`, `sigma = 0.20`,
  365 daily steps, `dt = 1/365`, borrowing at `r` up to 200%. Each fraction is rebalanced every
  day. 97 fractions: 0% to 200% every 2.5%, plus 45% to 55% every 0.5%, all on the same paths.
  20 seeds (0 to 19) with 5,000,000 one-year paths each, 100 million in total. Paths come in
  chunks of 10,000 with their own generator, so results do not depend on the thread count. The
  run took 1,056 s on 28 threads. Reproduce with:

  ```bash
  uv run python -m tp_final_rl.fixed_fraction --episodes 5000000 --output-dir runs/2026-12-06_fixed_fraction_sweep
  ```

- **Result:** The best fraction is 50% in all 20 seeds on the 2.5% grid. On the 0.5% grid it is
  50% in 15 seeds, and 49.5% or 50.5% in the other five. That fits a 0.005 bp gap measured
  with a 0.0045 bp standard error per seed. Pooled, 50% gives 2.50002% ± 0.20 bp. A parabola
  fitted to the pooled means between 40% and 60% peaks at 50.001% ± 0.084 points, where the
  interval comes from the spread across seeds. The daily model peaks at 50.000%. All 97 paired
  differences contain both theoretical values, the continuous `-(a - 0.5)**2 * sigma**2 / 2` and
  the exact daily expectation computed by quadrature, inside their 95% interval. Tables are in
  `summary.csv` and `per_seed.csv`, and the peak estimates in `results.json`, all under
  `runs/2026-12-06_fixed_fraction_sweep/`, together with the figure
  `fixed_fraction_sweep.pdf`.

  | Fraction | Mean (%) | 95% CI (bp) | Minus 50% (bp) | 95% CI (bp) | Continuous (bp) | Daily (bp) |
  | -------: | -------: | ----------: | -------------: | ----------: | --------------: | ---------: |
  |       0% |   2.0000 |      ± 0.00 |        -50.002 |     ± 0.196 |         -50.000 |    -49.999 |
  |      25% |   2.3750 |      ± 0.10 |        -12.501 |     ± 0.098 |         -12.500 |    -12.499 |
  |    47.5% |   2.4988 |      ± 0.19 |         -0.125 |     ± 0.010 |          -0.125 |     -0.125 |
  |    49.5% |   2.5000 |      ± 0.19 |         -0.005 |     ± 0.002 |          -0.005 |     -0.005 |
  |      50% |   2.5000 |      ± 0.20 |              0 |           0 |               0 |          0 |
  |    50.5% |   2.5000 |      ± 0.20 |         -0.005 |     ± 0.002 |          -0.005 |     -0.005 |
  |    52.5% |   2.4988 |      ± 0.21 |         -0.125 |     ± 0.010 |          -0.125 |     -0.125 |
  |    57.5% |   2.4888 |      ± 0.23 |         -1.125 |     ± 0.029 |          -1.125 |     -1.125 |
  |      75% |   2.3750 |      ± 0.29 |        -12.498 |     ± 0.098 |         -12.500 |    -12.499 |
  |     100% |   2.0000 |      ± 0.39 |        -49.997 |     ± 0.196 |         -50.000 |    -49.999 |
  |     150% |   0.4999 |      ± 0.59 |       -200.017 |     ± 0.392 |        -200.000 |   -200.022 |
  |     200% |  -2.0013 |      ± 0.78 |       -450.134 |     ± 0.588 |        -450.000 |   -450.142 |

- **Conclusion:** The simulation recovers Merton's fraction with a precision of about a tenth
  of a percentage point, and matches the theoretical curve from 0% to 200%. Holding 100% earns
  the same as the bond, and 200% loses 2% a year. The paired differences are almost noiseless
  because, without costs, the gap between two fractions depends on the path almost only through
  the final price, as `(a - 0.5) * sigma * W_T`. Their z-score is therefore close to
  `1000 * |a - 0.5|` at this sample size. This curve is the reference against which the trained
  agents' allocations are measured.
