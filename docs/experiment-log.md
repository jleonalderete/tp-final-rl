# Experiment log

Chronological record of runs. It's the source for the report's Development section and
diagnostic case study: every result that appears in the report needs an entry here.

- One entry per run or sweep that teaches something, failed ones included. New entries go at
  the end.
- The entry title is the run's directory name under `runs/`.
- Run from a clean commit and record its short hash, so the run can be reproduced and cited in
  the report.

Template:

```markdown
### YYYY-MM-DD_<description>

- **Author:**
- **Commit:**
- **Goal:** the question the run answers or the hypothesis it tests.
- **Configuration:** algorithm, hyperparameters, environment parameters, seeds.
- **Result:** concrete metrics and paths to figures.
- **Conclusion:** what we learned and the next step.
```

## PPO checkpoint logs

Each training seed writes a live `seed_<seed>/checkpoints.md` table and a `metrics.csv` file
under its run directory. Rows tagged `eval` use the same market paths at step zero, every
10,000 steps by default, and after the final update. The final `test` row uses a separate set
of market paths. TensorBoard shows the allocation and the benchmark under
`eval/mean_risky_fraction_pct` and `eval/merton_fraction_pct`.

Action MAE is the average absolute distance from Merton in percentage points. The paired gap
measures Merton minus PPO on the same paths and reports a 95% interval. Expected shortfall
uses the daily model's expected log growth for the actions the policy actually chose. Both
growth gaps are measured in basis points of log growth over the episode.

## Runs

### 2026-12-02_merton_baseline

- **Author:** Project team.
- **Commit:** `547a6b90320817de0f4722ccf51ac2eb56c96562`.
- **Goal:** Validate cost-free constant daily allocations against Merton and the expected return
  of the discrete model. Measure how well the simulation distinguishes neighboring fractions.
- **Configuration:** 10,000 shared one-year paths, market seed 42, and 41 targets in `[0, 1]` at
  2.5 percentage-point intervals. Annual `mu = 0.04`, `r = 0.02`, `sigma = 0.20`, with 365
  steps, `dt = 1/365`, initial wealth 1, and an initial risky fraction of 0. Reproduce with:

  ```bash
  uv run python -m tp_final_rl.evaluate --episodes 10000 --grid-points 41 --seed 42 --output-dir runs/2026-12-02_merton_baseline
  ```

- **Result:** The continuous and daily optima were both 50%. At 50%, the sample mean annual log
  growth was 2.6615% and the daily-model expectation was 2.5000%. The highest sample mean was
  2.6745% at 57.5%, selected descriptively from the same grid. The paired difference at 57.5%
  spans zero. Positive gaps below favor Merton. The raw data and summary are under
  `runs/2026-12-02_merton_baseline/`. [Figure](../report/figures/merton_baseline.pdf).

  | Risky fraction | Merton minus policy (bp) | Pointwise 95% interval (bp) | Daily-model gap (bp) |
  | -------------- | -----------------------: | --------------------------: | -------------------: |
  | 0%             |                    66.15 |              [46.74, 85.56] |                50.00 |
  | 47.5%          |                     0.93 |               [-0.04, 1.90] |                 0.12 |
  | 52.5%          |                    -0.68 |               [-1.65, 0.29] |                 0.12 |
  | 57.5%          |                    -1.30 |               [-4.21, 1.61] |                 1.12 |
  | 100%           |                    33.80 |              [14.38, 53.21] |                50.00 |

- **Conclusion:** The paired estimates favor 50% over both extreme allocations. The run leaves
  nearby fractions unresolved. Their theoretical gap is about 0.125 bp, while their interval
  half-width is about 0.971 bp. Scaling the half-width by the inverse square root of sample size
  suggests about 603,000 episodes for the half-width to match that gap at the observed variance.
  Use the numerical daily optimum as the reference when evaluating the agent.

### 2026-12-02_ppo_piloto_11_212953

- **Author:** Project team.
- **Commit:** `322b03b`, verified against the checkout recorded in the local reflog at launch.
- **Goal:** Check the first PPO training run and inspect the allocation learned from the 25%
  deterministic initialization.
- **Configuration:** PPO on CPU with seed 11, 100,000 steps, and the default cost-free one-year
  environment. The saved policy was evaluated deterministically on 256 additional paths, using
  per-episode seeds drawn with `default_rng(20261204).integers(0, 2**32, size=256)`.

  ```powershell
  uv run python -m tp_final_rl.train --seeds 11 --steps 100000 --output-dir runs/2026-12-02_ppo_piloto_11_212953
  ```

- **Result:** Training took about 106 seconds. The final policy targeted 14.82% at reset and
  averaged 15.36% across evaluation decisions, with a mean absolute error of 34.64 percentage
  points from Merton. The realized average annual log growth was 2.32% for PPO and 2.70% for
  Merton on the same paths. The paired gap (Merton minus PPO) was 38.40 bp, with an approximate
  95% interval of `[-45.82, 122.63]` bp. Integrating the one-step expected regret of each action
  with the daily-model quadrature gave 24.01 bp of annual expected regret. The logged critic
  loss moved from `5.36e-4` at step 2,000 to `4.51e-5` at step 100,000.

  | Training steps | Deterministic risky target | Source                   |
  | -------------: | -------------------------: | ------------------------ |
  |              0 |                     25.00% | Actor initialization     |
  |        100,000 |                     15.36% | Mean across 256 episodes |

- **Conclusion:** The saved policy moved away from 50% in this pilot. The realized paired gap
  had a wide interval. The final actions and model-based regret show a clear allocation error.
  The checkpoint logs of the next run will show when the policy moves away from Merton.
