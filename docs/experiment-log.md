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

### 2026-12-02_ppo_one_day_11

- **Author:** Project team.
- **Commit:** `87e2ec593e88b3e6bf5718abd293fef25b78cb47`.
- **Goal:** Check whether the allocation error seen in the annual pilot also appears when each
  episode has one decision and the policy starts each decision from the same observation.
- **Configuration:** PPO on CPU with seed 11 and 100,000 steps. Each episode lasted one day,
  with `dt = 1/365` and the same market parameters as the annual pilot. Checkpoints used 128
  paths from evaluation seed `20261202`. The final test used 1,024 paths from seed `20261203`.

  ```powershell
  uv run python -m tp_final_rl.train --seeds 11 --steps 100000 --horizon 1 --output-dir runs/2026-12-02_ppo_one_day_11
  ```

- **Result:** Training took about 93 seconds. The final deterministic target was 15.38%, a
  34.62 percentage-point error from Merton. The daily model's expected shortfall was
  0.06568 bp per day, equivalent to 23.97 bp per year if held as a fixed daily target. The
  realized final paired gap was 0.99 bp per day, with an approximate 95% interval of
  `[-1.27, 3.25]` bp per day. Full results are in `seed_11/checkpoints.md` and
  `seed_11/metrics.csv` under the run directory.

  | Training steps | Deterministic risky target |
  | -------------: | -------------------------: |
  |              0 |                     25.00% |
  |         10,000 |                     28.43% |
  |         60,000 |                     14.94% |
  |         90,000 |                      5.73% |
  |        100,000 |                     15.38% |

- **Conclusion:** The allocation error reappeared in the one-step probe. The final allocation
  was close to the annual pilot's 15.36% with the same seed. This comparison establishes that
  the error also arises with a fixed observation and an immediate terminal reward. Its cause
  remains open. The next planned comparison changes the rollout length from 1,000 to 5,000
  steps while matching the total step budget and training seeds.

### 2026-12-02_ppo_one_day_rollout_comparison

- **Author:** Project team.
- **Commit:** `e9229104c9656039311bb22e526adbd9c5f16328`.
- **Goal:** Test whether collecting more experience before each PPO update brings the policy
  closer to the 50% allocation in the one-day probe.
- **Configuration:** PPO on CPU, seeds `11`, `22`, and `33`, 100,000 steps per seed, and one-day
  episodes. The conditions used rollouts of 1,000 and 5,000 steps, yielding 100 and 20 rollout
  updates respectively. Both used minibatches of 100, 10 epochs per update, and the same
  optimizer and evaluation settings. Checkpoints used 128 shared paths every 10,000 steps.
  The final test used 1,024 separate shared paths. Both conditions ran concurrently and
  finished in about 5 minutes and 23 seconds each.

  ```powershell
  uv run --locked python -m tp_final_rl.train --seeds 11 22 33 --steps 100000 --horizon 1 --rollout-steps 1000 --output-dir runs/2026-12-02_ppo_one_day_rollout_comparison/rollout_1000
  uv run --locked python -m tp_final_rl.train --seeds 11 22 33 --steps 100000 --horizon 1 --rollout-steps 5000 --output-dir runs/2026-12-02_ppo_one_day_rollout_comparison/rollout_5000
  ```

- **Result:** The final allocations and mean absolute errors (MAE) at the 90,000- and
  100,000-step checkpoints were:

  | Seed | Final target, 1,000 | Final target, 5,000 | Late MAE, 1,000 (pp) | Late MAE, 5,000 (pp) |
  | ---: | ------------------: | ------------------: | -------------------: | -------------------: |
  |   11 |              15.38% |              26.94% |                39.45 |                24.07 |
  |   22 |              27.24% |              31.04% |                23.56 |                19.85 |
  |   33 |              43.14% |              33.21% |                 5.58 |                16.45 |

  Across the three seeds, the final MAE was 21.41 pp with 1,000 steps and 19.60 pp with 5,000.
  Mean late MAE was 22.86 pp and 20.12 pp, respectively. The 1,000-step control reproduced the
  preceding one-day probe's seed 11 metrics exactly. See the per-seed `checkpoints.md` and
  `metrics.csv` files in the sweep directory for the full curves.

- **Conclusion:** The larger rollout improved the final target and late MAE for seeds 11 and
  22 and worsened both for seed 33. The closest final target was 43.14%, and all six policies
  missed the agreed 5 pp tolerance at the final test. The mixed result leaves the 1,000-step
  rollout as the default for the annual environment.

### 2026-12-02_ppo_one_day_5000_500k_seed11

- **Author:** Project team.
- **Commit:** `f67e86c2db4eb35ec5d6d1e27173281c31553755`.
- **Goal:** Measure whether a longer training budget brings seed 11 closer to Merton in the
  one-day environment.
- **Configuration:** PPO on CPU with seed 11, one-day episodes, and 5,000-step rollouts.
  The budget increased from 100,000 to 500,000 steps with evaluation every 10,000. The first
  100,000 steps of checkpoint metrics exactly match seed 11 of the preceding 5,000-step arm.

  ```powershell
  uv run --locked python -m tp_final_rl.train --seeds 11 --steps 500000 --horizon 1 --rollout-steps 5000 --output-dir runs/2026-12-02_ppo_one_day_5000_500k_seed11
  ```

- **Result:** Training took about 460 seconds. The target rose from 26.94% at step 100,000 to
  32.34% at step 500,000, with a closest checkpoint of 36.74% at step 410,000. The final
  held-out action MAE was 17.66 percentage points. The daily model's expected shortfall at
  the final target was 6.24 bp per year if held as a fixed daily target. The realized paired
  gap was 0.49 bp per day with a 95% interval of `[-0.66, 1.64]` bp per day. The model and
  evaluation records are in `seed_11/` under the run directory.
- **Conclusion:** The additional 400,000 steps brought seed 11 closer to Merton. The closest
  checkpoint remained 13.26 percentage points from 50%, outside the agreed 5-point tolerance.

### 2026-12-02_ppo_one_day_500k_rollout_comparison

- **Author:** Project team.
- **Commit:** `01dcab1ac0dc954645931a6c42ad446bfde209d7` for the five new runs. Seed 11 with
  5,000-step rollouts comes from the preceding 500,000-step run at `f67e86c`. The source code
  and locked dependencies are identical between those commits.
- **Goal:** Compare rollout lengths at a 500,000-step budget across three matched seeds.
- **Configuration:** PPO on CPU with one-day episodes, seeds `11`, `22`, and `33`, and
  1,000- or 5,000-step rollouts. Both conditions used the same initialization, market,
  optimizer, and evaluation settings as the 100,000-step comparison. The new 1,000-step
  arm ran in about 22 minutes and 24 seconds, followed by about 14 minutes and 57 seconds
  for the two new 5,000-step runs.

  ```powershell
  uv run --locked python -m tp_final_rl.train --seeds 11 22 33 --steps 500000 --horizon 1 --rollout-steps 1000 --output-dir runs/2026-12-02_ppo_one_day_500k_rollout_comparison/rollout_1000
  uv run --locked python -m tp_final_rl.train --seeds 22 33 --steps 500000 --horizon 1 --rollout-steps 5000 --output-dir runs/2026-12-02_ppo_one_day_500k_rollout_comparison/rollout_5000
  ```

- **Result:** The final allocations and the mean absolute errors (MAE) across the
  490,000- and 500,000-step checkpoints were:

  | Seed | Final target, 1,000 | Final target, 5,000 | Late MAE, 1,000 (pp) | Late MAE, 5,000 (pp) |
  | ---: | ------------------: | ------------------: | -------------------: | -------------------: |
  |   11 |               0.00% |              32.34% |                50.00 |                18.23 |
  |   22 |              32.25% |              34.35% |                18.90 |                16.28 |
  |   33 |              61.67% |              45.62% |                11.47 |                 4.66 |

  Across the three seeds, final MAE was 26.48 pp with 1,000 steps and 12.56 pp with 5,000.
  Mean late MAE was 26.79 pp and 13.06 pp, respectively. Seed 33 with 5,000-step rollouts
  passed the 5 pp action-error and 1 bp annualized expected-shortfall tolerances at both
  late checkpoints and on the final test. Seed 33 with 1,000-step rollouts reached 49.80%
  at step 250,000 and moved to 61.67% by the end.

- **Conclusion:** The 5,000-step rollout improved final and late MAE in all three matched
  seeds at this longer budget. The criterion for recovery was met in one of the three seeds
  in that condition. The longer budget and larger rollout improved this one-day probe, and
  recovery across seeds remains unresolved.

### 2026-12-05_paired_updates

- **Commit:** `e03a32a6165daa63ef0c9044e5e68f8b118abede`, clean working tree at launch.
- **Question:** Does market noise send individual PPO updates away from the 50% optimum?
  When seed 11 reaches cash, does clipping hide an improvement in its raw policy mean?
- **Design:** Three one-day CPU runs, 500,000 steps each, 1,000 decisions per rollout,
  seeds 11, 22 and 33. From the same pre-update policy and Adam state, compare ten PPO
  epochs on the same raw actions in the same minibatch order. The training update uses
  realized log rewards. The copy uses the conditional expected log reward of each executed
  action, recomputes advantages and critic targets, and is discarded after that update.
  Reproduce each seed in a fresh directory:

  ```powershell
  foreach ($seed in 11, 22, 33) {
      uv run --locked python -m tp_final_rl.train --diagnose-updates --horizon 1 --steps 500000 --rollout-steps 1000 --seeds $seed --output-dir "runs/2026-12-05_paired_updates/run_$seed"
  }
  ```

- **Verification:** All 156 evaluation rows (including held-out tests) matched the historical
  1,000-step rollout arm exactly. Final actor, critic and Adam tensors matched for all three
  seeds. Final deterministic risky allocations were 0.00%, 32.25% and 61.67%.
- **Paired results:** The counts below cover the first 100 updates per seed. Error reduction is
  the decrease in absolute distance from 50%, in percentage points per update. Positive values
  mean the allocation moved closer to the optimum.

  | Seed | Observed away, expected closer | Observed closer, expected away | Mean observed reduction | Mean expected reduction |
  | ---: | -----------------------------: | -----------------------------: | ----------------------: | ----------------------: |
  |   11 |                             52 |                              0 |                  -0.096 |                   7.184 |
  |   22 |                             48 |                              0 |                   0.022 |                   5.659 |
  |   33 |                             39 |                              0 |                   0.181 |                   4.510 |

- **Seed 11 at the lower bound:** The first observed update to reach 0% ended at step
  194,000, between the historical 10,000-step checkpoints. It started at 0.81% and the
  paired copy reached 11.65%. From step 230,000 to 500,000, 51.92% of sampled actions were
  clipped to cash. Of the 119 updates in that window starting at a deterministic target of
  zero, the observed update returned to a positive allocation 17 times. The expected-reward
  copy did so all 119 times, reaching targets from 4.22% to 11.56%.
- **Interpretation:** Market noise materially changed update direction early, with the same
  actions, optimizer history and minibatches. Frequent clipping coincided with the extended
  periods at zero. Every late copy starting at zero moved far enough to execute a positive
  allocation, so the proposed signature of an improving mean hidden below the boundary did
  not occur in those copies. Both branches use clipping, which limits causal attribution to
  clipping itself. Each comparison measures the effect of one full PPO update along the
  observed trajectory. Estimating cumulative learning under expected rewards would require
  training that policy on its own rollouts.
- **Artifacts:** Each `run_<seed>/seed_<seed>/` under the run directory contains `updates.csv`
  (500 paired updates), `update_periods.csv` (all three prespecified windows),
  `paired_updates.pdf`, the evaluation checkpoints and the final model.

### 2026-12-05_two_shock_training

- **Commit:** `d6feb575d46389bc6cc2d87ecc11ac941f43b260`, clean working tree at launch.
- **Goal:** Test whether pairing opposite market innovations during one-day training improves
  recovery of the 50% allocation across seeds compared with averaging two independent shocks.
- **Design:** For each action, average the two realized log rewards before the PPO update.
  Both arms share the primary market stream for each seed. The independent arm has a separate
  seeded stream for the second shock. Train on CPU for 500,000 decisions per seed and arm,
  using 1,000-step rollouts and the same PPO settings. All checkpoint and test evaluations
  use the original single-shock environment. Check the 5 pp action-error tolerance at
  490,000 and 500,000 steps and on the final held-out test for each seed.
- **Launch:** One background worker runs both conditions for seed 11, then 22, then 33.
  Each run writes its own checkpoints and final model. The worker records job status,
  final allocation, final error and the three-checkpoint criterion in
  `runs/2026-12-05_two_shock_training/status.json`. To reproduce in a fresh output directory:

  ```powershell
  foreach ($seed in 11, 22, 33) {
      foreach ($mode in "antithetic", "independent") {
          uv run --locked python -m tp_final_rl.train --seeds $seed --horizon 1 --reward-mode $mode --steps 500000 --rollout-steps 1000 --output-dir "runs/2026-12-05_two_shock_training/${mode}_${seed}"
      }
  }
  ```

- **Result:** All six runs finished by 17:33 Argentina time. The table gives the deterministic
  risky allocation on the final 1,024 single-shock test episodes. The historical single-shock
  arm used the same seeds, decision budget and 1,000-step rollouts.

  | Seed | One shock (historical) | Two independent shocks | Two opposite shocks |
  | ---: | ---------------------: | ---------------------: | ------------------: |
  |   11 |                  0.00% |                 13.74% |              45.20% |
  |   22 |                 32.25% |                 19.26% |              51.92% |
  |   33 |                 61.67% |                 40.71% |              50.87% |

- **Stability:** All three opposite-shock policies met the prespecified 5 pp tolerance at both
  late checkpoints and on the held-out test. Zero independent-shock policies met it. Across the
  last ten evaluation checkpoints (410,000 through 500,000), the respective counts within
  tolerance were 30/30 and 0/30. These checkpoints are repeated observations of three policies.
- **Interpretation:** Mean final absolute error fell from 25.43 pp with two independent shocks
  to 2.53 pp with opposite shocks (historical single shock: 26.48 pp). Pairing opposite
  innovations cancels much of the common directional market movement in a decision's reward
  while preserving its expectation. Both paired arms used the same number of simulated outcomes.
  This result establishes recovery within tolerance for the three tested seeds on the one-day
  cost-free probe. Annual episodes and transaction costs require separate evaluation.

### 2026-12-05_annual_shock_comparison

- **Commit:** `7ebeb81e891a98b806dae889540c9a94c58b9d80`, clean working tree at launch.
- **Question:** Does daily antithetic reward averaging recover Merton over a 365-day episode
  when tomorrow's observation depends on today's decision and market return?
- **Design:** Three reward modes and three training seeds. Every agent starts at a 25% target,
  takes 500,000 daily decisions with PPO in 1,000-step rollouts and receives the same
  primary market innovations for a given seed. The primary shock alone sets realized wealth
  and tomorrow's risky fraction. The two paired modes average the primary daily log return
  with one counterfactual daily log return from the same action. Its innovation is either
  independent or opposite. The single-shock control uses the realized reward alone.
  A regression test checks every daily state, realized wealth and paired reward using
  fixed actions under common market paths, including reseeding and consecutive years.
- **Evaluation:** Deterministic actions on the same 128 ordinary one-shock years per
  checkpoint, then 1,024 separate shared years in the final test. The primary metric is the
  mean of the absolute daily deviations from 50%. Each seed must have at most 5 pp error at
  steps 490,000 and 500,000 and on the held-out test. Report the paired difference in annual
  log growth (Merton minus policy) with its uncertainty across test years.
- **Reproduce** with a new output directory for each mode:

  ```powershell
  foreach ($mode in "single", "independent", "antithetic") {
      uv run --locked python -m tp_final_rl.train --horizon 365 --steps 500000 --rollout-steps 1000 --reward-mode $mode --seeds 11 22 33 --eval-every 10000 --eval-episodes 128 --test-episodes 1024 --output-dir "runs/2026-12-05_annual_shock_comparison/$mode"
  }
  ```

- **Result:** All nine runs completed. Held-out mean absolute daily allocation errors,
  in percentage points from the 50% optimum, were:

  | Training reward | Seed 11 | Seed 22 | Seed 33 | Mean across seeds |
  | --------------- | ------: | ------: | ------: | ----------------: |
  | Single shock    |   33.44 |   15.01 |   37.46 |             28.63 |
  | Independent     |   31.96 |   22.30 |   39.42 |             31.23 |
  | Antithetic      |    6.54 |   12.46 |   10.66 |              9.89 |

- **Interpretation:** Opposite shocks reduced allocation error for every matched seed.
  All nine policies exceeded the 5 pp tolerance on the final test. Annual log growth
  for the antithetic policies ranged from 2.180% to 2.224%, compared with 2.175% for
  Merton on the same paths. Each paired 95% interval for the growth difference included
  zero. The matched-path results and intervals are in `results.md` and `comparison.csv`
  under the run directory. The learning curves are in `allocation_error.png`.

### 2026-12-05_annual_actor_time

- **Commit:** `8c024e1a6e0739dac26470f69cc9720f6180c7b7`, clean working tree at launch.
- **Question:** Does hiding remaining time from the actor help PPO recover the 50% allocation
  in annual cost-free episodes? At a fixed risky fraction of 40%, the preceding annual
  antithetic policies changed their allocations as the time-to-go input varied.
- **Design:** Mask the time coordinate before the actor's first layer and keep both inputs for
  the critic. The mask preserves the control's layer sizes, initial parameters and initial
  25% target. Train from scratch with opposite daily market shocks, using seeds 11, 22 and 33. Match each seed to its saved time-visible antithetic control in the preceding entry.
  Use 365-day episodes, 500,000 decisions per seed, 1,000-step rollouts and the same market
  and evaluation seeds. Each run writes its model and checkpoint metrics under
  `run_<seed>/seed_<seed>/`.
- **Criterion:** At most 5 pp mean absolute daily allocation error at steps 490,000 and
  500,000 on 128 shared years, and on the final 1,024 separate single-shock years. Compare
  all three seeds, using realized annual log growth against Merton on the same paths.
- **Reproduce** from the training revision using fresh output directories:

  ```powershell
  foreach ($seed in 11, 22, 33) {
      uv run --locked python -m tp_final_rl.train --hide-actor-time --reward-mode antithetic --horizon 365 --steps 500000 --seeds $seed --rollout-steps 1000 --eval-every 10000 --eval-episodes 128 --test-episodes 1024 --output-dir "runs/2026-12-05_annual_actor_time/run_$seed"
  }
  ```

- **Results:** All three runs completed. Final daily allocation errors and mean targets
  on the same 1,024 held-out years were:

  | Seed | MAE with time (pp) | MAE without time (pp) | Mean target without time |
  | ---: | -----------------: | --------------------: | -----------------------: |
  |   11 |               6.54 |                 17.73 |                   32.27% |
  |   22 |              12.46 |                  0.21 |                   50.21% |
  |   33 |              10.66 |                  4.49 |                   54.44% |

- **Interpretation:** Hiding time reduced mean final daily MAE from 9.89 to 7.48 pp.
  Seeds 22 and 33 met all three checks; seed 11 underallocated more than its control.
  At a fixed risky fraction of 40%, all three masked actors gave the same target across
  the five tested times. Removing calendar dependence helped two seeds, while the allocation
  level still depended on the training seed. See `results.md` and `comparison.csv` in the
  run directory for paired annual log-growth intervals and checkpoint errors.

### 2026-12-05_annual_stronger_signal

- **Commit:** `0813625a33d372a53dcb3b7da1d4736cd169cfc7`.
- **Question:** Can PPO recover the 50% allocation across seeds when the market provides a
  stronger reward signal? Increase annual risky drift from 4% to 10% and volatility from
  20% to 40%, with the risk-free rate at 2%. The continuous and numerical daily optima
  remain at 50%. The expected annual log-growth advantage of 50% over 25% increases
  from 12.50 to 49.99 bp.
- **Design:** Match the preceding annual time-hidden actor runs by seed and training budget.
  Train on opposite daily shocks and evaluate on 1,024 held-out years with ordinary single
  shocks at the new calibration. The final test uses the same standardized innovations in
  both markets. Check daily allocation MAE against the 5 pp tolerance at 490,000 and
  500,000 steps and on the final test. The batch writes status and comparison artifacts
  under `runs/2026-12-05_annual_stronger_signal/`.
- **Reproduce** with a fresh output directory:

  ```powershell
  foreach ($seed in 11, 22, 33) {
      uv run --locked python -m tp_final_rl.train --mu 0.10 --sigma 0.40 --horizon 365 --hide-actor-time --reward-mode antithetic --seeds $seed --steps 500000 --output-dir "runs/2026-12-05_annual_stronger_signal/run_$seed"
  }
  ```

- **Result:** All three runs completed 500,000 decisions. The held-out mean absolute daily
  allocation error fell from 7.48 to 4.01 pp across seeds. The new calibration again met
  the three-checkpoint criterion in two of three seeds.

  | Seed | Original error (pp) | New error (pp) | New mean risky target | New criterion met |
  | ---: | ------------------: | -------------: | --------------------: | :---------------: |
  |   11 |               17.73 |           3.92 |                46.08% |        Yes        |
  |   22 |                0.21 |           0.68 |                50.59% |        Yes        |
  |   33 |                4.49 |           7.42 |                42.58% |        No         |

- **Interpretation:** The higher-drift, higher-volatility calibration improved the mean
  allocation error by bringing seed 11 within tolerance. Seed 33 moved outside tolerance.
  Seed sensitivity persisted at the matched training budget. All three paired 95% intervals
  for annual log growth versus Merton included zero in the new market.
  Per-seed metrics and checkpoint comparisons are in `results.md` and `comparison.csv`.

### 2026-12-05_sac_comparison

- **Commit:** `7dccb4ab86b3ca7b8481207ef2cef692bf1e5491`, clean at launch.
- **Pull request:** [#4](https://github.com/jleonalderete/tp-final-rl/pull/4).
- **Goal:** Compare SAC with the existing antithetic PPO runs in the original cost-free
  market. Use seeds 11, 22 and 33, 500,000 decisions for each seed and horizon, and horizons
  of one and 365 days. The annual actor ignores remaining time and both critics observe it.
- **Configuration:** Start the deterministic target at 25% and use undiscounted returns.
  SAC uses 1,000 warm-up decisions, batches of 100, two 32-unit hidden layers, a training
  reward multiplier of 1,000 and a fixed entropy coefficient of 0.001 in the scaled units.
  The multiplier sets the numerical scale of the critic targets. The entropy coefficient
  sets the weight of exploration relative to the scaled reward. Evaluation uses the same
  single-shock paths and unscaled growth metrics as PPO.
- **Criterion:** Daily mean absolute allocation error at or below 5 pp at 490,000 and
  500,000 steps and on the final 1,024 held-out episodes. The run directory records progress
  in `status.json` and writes the six final results to `results.csv`.
- **Reproduce** with fresh output directories:

  ```powershell
  uv run --locked python -m tp_final_rl.train --algorithm sac --horizon 1 --reward-mode antithetic --seeds 11 22 33 --steps 500000 --output-dir runs/2026-12-05_sac_one_day
  uv run --locked python -m tp_final_rl.train --algorithm sac --horizon 365 --hide-actor-time --reward-mode antithetic --seeds 11 22 33 --steps 500000 --output-dir runs/2026-12-05_sac_annual
  ```

- **Results:** All six runs completed. Every seed met the 5 pp criterion at both late
  checkpoints and on the held-out test for both horizons. Final test results were:

  | Seed | One-day mean target | One-day MAE (pp) | Annual mean target | Annual daily MAE (pp) |
  | ---: | ------------------: | ---------------: | -----------------: | --------------------: |
  |   11 |              51.09% |             1.09 |             51.97% |                  2.00 |
  |   22 |              50.11% |             0.11 |             50.07% |                  0.07 |
  |   33 |              51.27% |             1.27 |             51.26% |                  1.26 |

- **Comparison:** Mean final allocation error across seeds was 0.82 pp for one day and
  1.11 pp for 365 days, compared with 2.53 and 7.48 pp for the corresponding PPO runs.
  The annual recovery count rose from two of three with PPO to three of three with SAC.
  For each annual SAC policy, the paired 95% interval for log growth versus Merton included
  zero. This comparison matches the number of market decisions across the tested
  configurations. SAC and PPO use different training updates and exploration settings.

### 2026-12-05_sac_cost_overnight

- **Commit:** `51305455b79c40b061bacd8fc8d7528616c8ce9a`, clean at launch.
- **Pull request:** [#5](https://github.com/jleonalderete/tp-final-rl/pull/5).
- **Goal:** Check how closely SAC approximates the finite-horizon no-trade policy and
  whether its inaction region widens with proportional fees.
- **Configuration:** Monthly decisions over ten years, leverage capped at two, random
  initial risky fractions, and three seeds (11, 22, 33) per cost. Train for 500,000
  decisions per run using the environment's control variate. Test on 512 shared
  trajectories with realized log rewards at each cost.
- **Evaluation:** Compare with the dynamic-programming band, capped buy-and-hold,
  and rebalancing to Merton after every decision. Record allocation error near the band,
  fees paid, turnover and paired terminal log-growth differences. Count target changes
  of at most 0.5 percentage points as approximate inaction for the grid diagnostic.
  The grid records the SAC and benchmark actions across all 120 decisions.
- **Reproduce** in a fresh output directory:

  ```powershell
  foreach ($cost in 0.005, 0.001, 0.01) {
      foreach ($seed in 11, 22, 33) {
          $basisPoints = [int]($cost * 10000)
          uv run --locked python -m tp_final_rl.train_costs --cost $cost --seed $seed --steps 500000 --output-dir "runs/2026-12-05_sac_cost_overnight/cost_${basisPoints}bp_seed_$seed"
      }
  }
  ```

- **Results:** All nine runs completed at 02:55 on December 6, Argentina time. The table
  reports means across three seeds. Early inaction is the share of grid points inside
  the benchmark's initial band where the target differs from the current fraction by at
  most 0.5 percentage points. Growth differences are in basis points over ten years.

  | Cost per side | Initial benchmark band | Initial inaction inside band | Target MAE near initial band (pp) | Benchmark minus SAC (bp) | SAC minus fixed 50% (bp) |
  | ------------: | :--------------------: | ---------------------------: | --------------------------------: | -----------------------: | -----------------------: |
  |          0.1% |      46.3%–53.7%       |                         0.0% |                              6.35 |                    14.17 |                    -9.76 |
  |          0.5% |      43.0%–57.0%       |                        64.4% |                              4.65 |                    21.52 |                    31.68 |
  |            1% |      41.0%–59.1%       |                        84.7% |                              3.42 |                     5.42 |                   121.52 |

- **Band shape:** On the 0.5 pp grid, the widest contiguous approximate-inaction region
  intersecting the initial benchmark band averaged 0, 9.5 and 18.3 pp as costs rose.
  A width of zero here means no grid point met the threshold inside the initial band.
  The regions could be offset from the benchmark edges, and the initial inaction share
  at 0.5% varied from 20.7% to 89.7% across seeds. At the final decision, average inaction
  inside the wider benchmark band was 2.8%, 9.7% and 25.3%, respectively.
- **Interpretation:** SAC learned wider regions of approximate inaction at the start
  as fees rose and reduced turnover relative to the fixed-target policy in all nine
  runs. The full finite-horizon band remained difficult to match, especially at the
  last decision. Eight of nine paired 95% growth intervals against the benchmark
  included zero. Seed 11 at 0.1% had a positive benchmark advantage.

### 2026-12-06_ppo_cost_comparison

- **Commit:** `a768a6a160e3ca6cfdefff13e591054e1714047a`, clean at launch.
- **Pull request:** [#5](https://github.com/jleonalderete/tp-final-rl/pull/5).
- **Goal:** Compare PPO and SAC on the finite-horizon no-trade band at the same market
  decision budget.
- **Configuration:** Match the SAC cost levels, training seeds, randomized initial
  allocations, 500,000 decisions per run, control variate, and 512 held-out paths.
  Use PPO's existing 1,000-step rollouts, unscaled training rewards, and an actor
  that observes time remaining. Initialize both policies at a deterministic 50%
  target given the 200% maximum risky fraction.
- **Evaluation:** Use the same grid, approximate inaction threshold, benchmark and
  comparison policies as the SAC runs. The batch records its progress and final
  metrics in `runs/2026-12-06_ppo_cost_comparison/`.
- **Reproduce** in fresh output directories:

  ```powershell
  foreach ($cost in 0.005, 0.001, 0.01) {
      foreach ($seed in 11, 22, 33) {
          $basisPoints = [int]($cost * 10000)
          uv run --locked python -m tp_final_rl.train_costs --algorithm ppo --cost $cost --seed $seed --steps 500000 --output-dir "runs/2026-12-06_ppo_cost_comparison/cost_${basisPoints}bp_seed_$seed"
      }
  }
  ```

- **Results:** All nine policies completed 500,000 decisions and evaluation on the 512
  held-out paths. The initial inaction share is the mean across seeds of the fraction
  of grid points inside the benchmark band where the allocation changes by at most
  0.5 pp. Growth gaps are means across seeds, in basis points of ten-year log growth.

  | Cost per side | PPO initial inaction | SAC initial inaction | Benchmark minus PPO (bp) | Benchmark minus SAC (bp) |
  | ------------: | -------------------: | -------------------: | -----------------------: | -----------------------: |
  |          0.1% |                11.1% |                 0.0% |                     4.67 |                    14.17 |
  |          0.5% |                 4.6% |                64.4% |                    43.77 |                    21.52 |
  |            1% |                 0.0% |                84.7% |                     5.01 |                     5.42 |

- **Interpretation:** The average width of PPO's longest approximate-inaction interval
  intersecting the benchmark band at the start was 0.5, 0.5 and 0 pp as costs rose.
  PPO missed the widening pattern that SAC showed. At 1%, both methods had similar
  mean log growth on the test paths, while PPO traded more and rarely matched the
  benchmark's inaction decisions. A small growth gap can coexist with different policies.
- **Artifacts:** A Windows file lock interrupted the batch status writer during the final
  group. All nine final model archives, test rows and action grids were verified. The
  batch status and `comparison.csv` were reconstructed from those files.

### 2026-12-06_capital_iq_policy_stress

- **Source:** Repository revision `ea1588a`. The SAC and PPO checkpoints came from
  `5130545` and `a768a6a`, respectively, both from [PR #5](https://github.com/jleonalderete/tp-final-rl/pull/5).
  The Capital IQ extract and evaluation script are local artifacts. The run's
  `provenance.json` records their hashes and the hashes of all 18 checkpoints.
- **Question:** After an observed price move, how often does a policy trade inside the
  model's initial no-trade band, and how close does it get to the edge from outside?
- **Design:** Take the earliest available 30-day return per issuer from the November
  Capital IQ event extract. Apply each of the 256 returns to three starting risky
  fractions: 50%, the lower edge, and the upper edge. Cash grows at 2% continuously
  compounded for 30/365 years. Treat the resulting fraction as an initial state and
  query the deterministic checkpoint with all 120 decisions remaining. Compare its
  target with the initial DP policy at that same fraction. Each checkpoint reproduced
  its saved initial action grid within 0.000002 in target fraction.
- **Results:** Starting at 50%, the table gives the number of issuer states inside
  the DP band and the share where the agent changed its allocation by at most 0.5 pp,
  averaged over training seeds 11, 22 and 33.

  | Cost per side | Issuers inside | SAC inaction | PPO inaction |
  | ------------: | -------------: | -----------: | -----------: |
  |          0.1% |            228 |         0.0% |         4.8% |
  |          0.5% |            252 |        66.3% |         5.8% |
  |            1% |            254 |        99.3% |         0.0% |

- **Edge response:** At a 0.5% fee, 138 issuers moved outside from the lower edge
  and 118 from the upper edge. The mean absolute target errors on those outside
  states were 1.31 and 1.10 pp for SAC, versus 7.00 and 5.31 pp for PPO. At 0.1%,
  PPO was closer to the reference from both edges (2.92 and 4.93 pp versus 6.33
  and 5.89 pp for SAC).
- **Scope:** All windows start on November 1–4, 2026 and overlap across issuers.
  The experiment measures one allocation decision per scenario against the synthetic
  model's rule. It does not estimate a subsequent realized portfolio return.
- **Artifacts:** The run directory contains the evaluator, per-company decisions,
  per-seed metrics, averages across seeds and TensorBoard scalars.

### 2026-12-05_learned_model_planning

- **Author:** Joaquín, with Claude Code.
- **Commit:** `70e8552` (PR #6).
- **Goal:** Measure how many observed returns a model-based agent needs to plan a band close to
  the exact one, as the reference for the model-free runs with costs.
- **Configuration:** `MONTHLY_TEN_YEARS` at a 0.5% cost per side. The agent estimates the drift
  and volatility by maximum likelihood from N monthly risky returns, solves the band of the
  estimated market by dynamic programming (801 targets), and follows it in the true market.
  200 replications for each N, seed 20261205. The loss is exact: both bands are evaluated by
  dynamic programming from the Merton fraction, without simulation.
- **Reproduce** with a fresh output directory:

  ```bash
  uv run python -m tp_final_rl.learned_model --workers 24 --output-dir runs/2026-12-05_learned_model_planning
  ```

- **Result:** The exact band at the start is [0.430, 0.570]. Mean absolute errors and losses of
  log growth over the ten years:

  | Observed steps | Drift error | Lower edge error | Upper edge error | Mean loss | Median loss |
  | -------------: | ----------: | ---------------: | ---------------: | --------: | ----------: |
  |            120 |      0.0474 |            0.627 |            0.676 |    0.1291 |     0.05146 |
  |          1,200 |      0.0165 |            0.369 |            0.391 |    0.0418 |     0.02944 |
  |         12,000 |      0.0049 |            0.122 |            0.122 |    0.0044 |     0.00196 |
  |        120,000 |      0.0017 |            0.043 |            0.043 |    0.0005 |     0.00020 |
  |      1,200,000 |      0.0005 |            0.013 |            0.013 |    0.0000 |     0.00002 |

- **Conclusion:** The errors fall as one over the square root of the sample, the rate of the
  drift estimate, and the band's width is right from the start because the volatility is
  learned quickly. Placing the band within 5 pp takes about 120,000 monthly steps, ten
  thousand years of data. No method can beat that information limit on the drift, so it is
  the reference for PPO: a model-free agent that needs many more steps is paying for
  something other than the market's noise. Next: the PPO study at the same cost.

### 2026-12-05_band_ppo_hpo

- **Commit:** `70e8552`. **Pull request:** #6.
- **Goal:** Find PPO hyperparameters that learn the no-trade band at one cost, to reuse at the
  other costs.
- **Configuration:** `MONTHLY_TEN_YEARS` at a 0.5% cost per side, with a random initial fraction
  so the agent sees both sides of the band. Optuna, TPE sampler with median pruning over five
  checkpoints, 1M steps per trial, 24 processes for 90 minutes. The objective is the mean
  absolute gap between the deterministic policy's target and the exact band policy, over 81
  fractions in [0, 2] and 18 steps of the episode. Searched: rollout length, learning rate,
  batch size, GAE lambda, entropy coefficient, initial action noise, and the control variate.
  Each trial's seed is its number.
- **Reproduce** with a fresh output directory:

  ```bash
  uv run python -m tp_final_rl.band_ppo hpo --steps 1000000 --timeout-minutes 90 --workers 24 --output-dir runs/2026-12-05_band_ppo_hpo
  ```

- **Result:** 1,692 trials, 381 completed and 1,311 pruned. An untrained policy scores 0.286.
  The best trial scores 0.018: 240 steps per environment per update, learning rate 1.76e-3,
  batch size 64, GAE lambda 0.889, entropy coefficient 8.3e-6, initial noise 0.286, control
  variate on. The ten best trials all use the control variate, and nine of them 240-step
  rollouts with learning rates between 1.8e-3 and 2.9e-3. Of the completed trials, 366 use the
  control variate (best 0.018, median 0.084) and 15 don't (best 0.043, median 0.117).
- **Conclusion:** PPO places the band within 2 pp in 1M steps, when the reward is stripped of
  the market's shock. The control variate uses the shock, which a model-based agent that only
  sees returns can't separate from the drift, so this result isn't bound by the learned-model
  reference. The best score comes from one seed chosen among many, so it's optimistic. Next:
  the best settings at every cost with three fresh seeds.

### 2026-12-06_band_ppo_costs

- **Commit:** `70e8552`. **Pull request:** #6.
- **Goal:** Train the study's best settings at every cost with fresh seeds, to see whether the
  band is learned and how it widens with the cost.
- **Configuration:** The best settings of `2026-12-05_band_ppo_hpo`, constant learning rate
  1.76e-3, `MONTHLY_TEN_YEARS` with a random initial fraction and the control variate. Costs
  0, 0.1%, 0.25%, 0.5%, and 1%; seeds 11, 22, and 33; 10M steps per run, evaluated at 20
  checkpoints.
- **Reproduce** with a fresh output directory:

  ```bash
  uv run python -m tp_final_rl.band_ppo train --settings runs/2026-12-05_band_ppo_hpo/best.json --steps 10000000 --workers 15 --output-dir runs/2026-12-06_band_ppo_costs
  ```

- **Result:** Band error per run, lowest over the checkpoints and final. An untrained policy
  scores about 0.29.

  | Cost  | Lowest, seeds 11 / 22 / 33 | Final, seeds 11 / 22 / 33 |
  | ----- | -------------------------- | ------------------------- |
  | 0     | 0.022 / 0.025 / 0.015      | 0.500 / 0.061 / 0.054     |
  | 0.1%  | 0.028 / 0.017 / 0.077      | 0.483 / 0.605 / 0.140     |
  | 0.25% | 0.020 / 0.021 / 0.020      | 0.616 / 0.652 / 0.526     |
  | 0.5%  | 0.034 / 0.072 / 0.055      | 0.073 / 0.175 / 0.212     |
  | 1%    | 0.035 / 0.097 / 0.088      | 0.255 / 1.450 / 0.459     |

  Ten of the fifteen runs jump within one checkpoint from an error below 0.25 to one of 0.5 or
  more, between 3M and 9.5M steps. They land on a policy that holds only cash, one that
  never trades, or one that always borrows to the limit, and most have not recovered by the
  end.

- **Conclusion:** The agent finds the band and then loses it: ten runs get within 4 pp of the
  exact policy at some checkpoint, and three end within 8 pp. The settings were chosen at 1M
  steps, and their constant learning rate is too large for a run ten times longer; this cause
  is a hypothesis, tested in the next entry. The final policies of this run are not usable.

### 2026-12-06_band_ppo_costs_lr_decay

- **Commit:** `2983aba`, launched from its code before it was committed. **Pull
  request:** #6.
- **Goal:** Test whether lowering the learning rate during training removes the collapses of
  `2026-12-06_band_ppo_costs`.
- **Configuration:** As that entry, but the learning rate falls linearly from 1.76e-3 to zero,
  in one step per checkpoint, and each run has 5M steps.
- **Reproduce** with a fresh output directory:

  ```bash
  uv run python -m tp_final_rl.band_ppo train --settings runs/2026-12-05_band_ppo_hpo/best.json --steps 5000000 --decay-learning-rate --workers 15 --output-dir runs/2026-12-06_band_ppo_costs_lr_decay
  ```

- **Result:** Final band error, and the final targets at the first step from fractions 0 and 2,
  which estimate the band's edges:

  | Cost  | Exact band     | Seed 11               | Seed 22               | Seed 33               |
  | ----- | -------------- | --------------------- | --------------------- | --------------------- |
  | 0     | [0.500, 0.500] | 0.041, [0.542, 0.540] | 0.030, [0.466, 0.467] | 0.084, [0.579, 0.542] |
  | 0.1%  | [0.463, 0.537] | 0.058, [0.322, 0.483] | 0.023, [0.541, 0.542] | 0.066, [0.374, 0.653] |
  | 0.25% | [0.447, 0.553] | 0.059, [0.541, 0.600] | 0.038, [0.443, 0.619] | 0.092, [0.142, 0.512] |
  | 0.5%  | [0.430, 0.570] | 0.105, [0.035, 0.665] | 0.269, [0.178, 1.004] | 0.123, [0.340, 0.752] |
  | 1%    | [0.410, 0.591] | 0.550, [0.000, 0.000] | 0.461, [0.000, 1.593] | 0.100, [0.000, 0.683] |

- **Conclusion:** The decay removes the late collapses: every run up to a 0.25% cost ends
  within 10 pp of the exact policy, and the three without costs target between 0.47 and 0.58
  against Merton's 0.50. It does not make the bands accurate. The learned band widens with the
  cost much faster than the exact one, mostly on the buying side: at 0.5% and 1% the agent
  buys too little or nothing from cash, and two of the three runs at 1% fail early. The cube
  root law can't be read from these edges. Buying from cash costs now and pays back over the
  rest of the episode, so the lower edge depends on the critic's long-horizon estimate; this
  explanation has not been checked.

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

### 2026-12-06_td3_cost_comparison

- **Commit:** `fc92ba9`, clean at launch.
- **Pull request:** [#9](https://github.com/jleonalderete/tp-final-rl/pull/9), stacked on
  [#5](https://github.com/jleonalderete/tp-final-rl/pull/5).
- **Goal:** Test whether a deterministic policy learns the no-trade band better than a
  stochastic one. PPO and SAC optimize a noisy policy that pays a fee for every sampled
  move, which may make it hard to learn to stay still. TD3 learns a deterministic policy
  and explores with noise added outside it.
- **Configuration:** The environment, seeds, decision budget, control variate, randomized
  initial fractions and 512 test paths of `2026-12-05_sac_cost_overnight`. Costs of 0.1%,
  0.5% and 1% per side, plus 0% as a control against Merton's 50%. Seeds 11, 22 and 33, so
  12 runs of 500,000 decisions. TD3 copies every setting it shares with SAC: two 32-unit
  hidden layers, undiscounted returns, the training reward multiplier of 1,000, batches of
  100, 1,000 warm-up decisions, learning rate 0.0003, and a deterministic initial target
  of 50%. Its own parameters were fixed before the sweep, in points of risky fraction:
  Gaussian exploration noise with a standard deviation of 10 points, target smoothing
  noise of 2 points clipped at 5, and the default actor delay of 2. One action unit spans
  100 points at the 200% cap, so the library receives 0.1, 0.02 and 0.05. Its default
  smoothing of 0.2 units would be 20 points, wider than the 7 to 18 point initial bands.
- **Evaluation:** The grid, inaction threshold, benchmark band and metrics of the SAC and
  PPO cost runs, unchanged. At 0% the benchmark band collapses to 50%, so the target
  error near the band is the error against Merton.
- **Predictions, recorded before the sweep:**
  1. If the hypothesis holds, TD3 matches or beats SAC on initial inaction inside the band
     at all three costs, and clearly beats PPO.
  2. Without costs, TD3 lands close to SAC, around 1 pp of allocation error.
  3. If TD3 behaves like PPO, the hypothesis is rejected and SAC's advantage comes from
     something else.
- **Limitations:** Three seeds per configuration and no hyperparameter search. TD3 and
  SAC differ in more than the policy type (entropy bonus, target smoothing, actor delay),
  so the result can support or weaken the hypothesis but not prove it. The SAC reference
  for prediction 2 comes from the daily cost-free runs, not from this monthly setting.
- **Reproduce** in a fresh output directory:

  ```bash
  for cost in 0 0.001 0.005 0.01; do
      for seed in 11 22 33; do
          bp=$(python -c "print(round($cost * 10000))")
          uv run --locked python -m tp_final_rl.train_costs --algorithm td3 --cost "$cost" --seed "$seed" --steps 500000 --output-dir "runs/2026-12-06_td3_cost_comparison/cost_${bp}bp_seed_$seed" &
      done
  done
  wait
  ```

- **Results:** All 12 runs completed 500,000 decisions and the 512-path test, in 25
  minutes of wall time on 12 single-thread processes. Inaction and target error are at the
  first decision, on the grid. Growth gaps are in basis points of ten-year log growth,
  benchmark minus agent, and the interval is the mean half-width of the per-seed paired
  95% intervals. Turnover and fees are per path; fees are in basis points of initial
  wealth. SAC and PPO values come from the entries above; their runs recorded no
  intervals, turnover or fees, and PPO recorded no target error.

  | Cost per side | Initial inaction PPO / SAC / TD3 | Target MAE near band SAC / TD3 (pp) | Benchmark minus PPO / SAC / TD3 (bp) | TD3 95% half-width (bp) | TD3 / band turnover | TD3 / band fees (bp) |
  | ------------: | -------------------------------: | ----------------------------------: | -----------------------------------: | ----------------------: | ------------------: | -------------------: |
  |          0.1% |              11.1% / 0.0% / 2.2% |                         6.35 / 8.09 |                 4.67 / 14.17 / 53.80 |                   53.62 |       1.784 / 0.858 |         19.98 / 9.00 |
  |          0.5% |              4.6% / 64.4% / 100% |                         4.65 / 6.52 |                43.77 / 21.52 / -8.20 |                   39.59 |       0.777 / 0.711 |        41.71 / 36.87 |
  |            1% |             0.0% / 84.7% / 74.8% |                         3.42 / 6.01 |                   5.01 / 5.42 / 9.11 |                   39.52 |       0.817 / 0.657 |        88.03 / 68.10 |

  TD3 per seed (11, 22, 33):

  | Cost per side |   Initial inaction | Target MAE near band (pp) | Benchmark minus TD3 (bp, paired 95% interval) |           Turnover |           Fees (bp) |
  | ------------: | -----------------: | ------------------------: | :-------------------------------------------- | -----------------: | ------------------: |
  |            0% |          — / — / — |        3.64 / 7.48 / 4.23 | 3.4 ± 37.4 / -3.2 ± 39.4 / -2.1 ± 35.3        | 1.99 / 2.02 / 2.13 |           0 / 0 / 0 |
  |          0.1% |       6.7 / 0 / 0% |       3.67 / 3.42 / 17.17 | 13.0 ± 25.2 / 21.8 ± 33.1 / 126.6 ± 102.5     | 1.94 / 1.68 / 1.73 |  21.5 / 18.6 / 19.9 |
  |          0.5% |   100 / 100 / 100% |        6.26 / 6.87 / 6.43 | -7.6 ± 39.4 / -16.1 ± 42.4 / -1.0 ± 37.0      | 0.83 / 0.76 / 0.74 |  45.3 / 41.2 / 38.7 |
  |            1% | 86.5 / 100 / 37.8% |        6.38 / 6.35 / 5.30 | -2.7 ± 38.9 / -9.7 ± 39.5 / 39.7 ± 40.2       | 0.80 / 0.67 / 0.99 | 86.3 / 71.7 / 106.2 |

- **Without costs:** The benchmark band collapses to 50%, so the target error near it is
  the error against Merton: 5.12 pp at the first decision (3.64, 7.48, 4.23 by seed) and
  6.95 pp averaged over all 120 decisions on fractions from 30% to 70%. Mean log growth
  matched the benchmark within 1 bp, with every interval including zero.
- **Band shape:** At the first decision, TD3's widest approximate-inaction region
  intersecting the benchmark band averaged 0.3, 26.5 and 23.8 pp as costs rose, against
  benchmark widths of 7.4, 14 and 18.1 pp. At 0.5% and 1% the region covers the band but
  is wider and shifted up (for example 42%–70.5% for seed 22 at 0.5%), so full inaction
  inside the band partly reflects a policy that also holds where it should trade. At the
  last decision, inaction inside the much wider benchmark band was 2.2%, 15.9% and 18.0%.
- **Predictions:**
  1. Partly met. TD3 beat SAC on initial inaction at 0.1% (2.2% against 0.0%, both near
     zero) and 0.5% (100% against 64.4%), but not at 1% (74.8% against 84.7%; seed 33 held
     at only 37.8%). It clearly beat PPO at 0.5% and 1%, not at 0.1% (2.2% against 11.1%).
  2. Not met. The error against Merton was 5 to 7 pp, not about 1 pp. The SAC reference
     came from daily cost-free runs, so this comparison is loose.
  3. Not met. TD3 did not behave like PPO: at 0.5% and 1% it held inside the band in at
     least 75% of grid points on average, where PPO held in 5% or less.
- **Interpretation:** The results support the hypothesis at the two higher costs: the
  deterministic policy learned to stay still at least as often as SAC and far more than
  PPO. They do not prove it, because TD3 and SAC also differ in the entropy bonus, target
  smoothing and actor delay, and there are three seeds per cost. TD3's inaction regions
  are wider than the benchmark and its targets are less precise near the band (6 to 8 pp
  against SAC's 3.4 to 6.4), and at 0.1% it neither held nor grew as well (seed 33 lost
  127 bp to the benchmark). Except for that seed and seed 33 at 1%, every paired
  interval against the benchmark included zero.
- **Artifacts:** `results.csv` and `results.txt` in the run directory hold the per-seed and
  mean metrics; each run directory holds `config.json`, `eval.csv`, `test.csv`,
  `policy_grid.csv`, TensorBoard logs and `model.zip`.

### 2026-12-06_band_cloning

- **Commit:** `173816c`. **Pull request:** [#10](https://github.com/jleonalderete/tp-final-rl/pull/10).
- **Goal:** Find out whether the 32x32 actor that PPO uses can represent the exact band policy
  at all, separating the network's capacity from what reinforcement learning manages to learn.
- **Configuration:** No reinforcement learning. The actor of `build_model` (same architecture,
  activation, and action rescaling) is fit by regression to the exact policy of `solve_band`:
  the current fraction clipped to the band of its step. Each iteration draws 4,096 new states,
  with the fraction uniform in [0, 2] and the step uniform in 0 to 119, and takes one Adam step
  (learning rate 1e-3) on the squared error of the target fraction; only the mean is trained.
  Stopping rule, fixed before the run: every 250 iterations the squared error on a fixed sample
  of 16,384 states is measured, and training stops once it has not dropped by 1% from its best
  value in 10 evaluations in a row, or after 15,000 iterations. The cap is a fixed budget,
  chosen after a smoke run (0.5%, 32x32, seed 11) in which the band error was flat from about
  12,000 iterations while the validation error was still falling slowly, so runs are expected
  to stop at the cap. `MONTHLY_TEN_YEARS`; costs
  0.1%, 0.25%, 0.5%, and 1%; widths 32x32, 64x64, and 128x128; seeds 11, 22, and 33; one CPU
  thread per run. Measures on the grid of `policy_targets`: band error, largest gap, and the
  mean gap over states within 2 pp of either edge, where the policy has its kinks.
- **Prediction, written before the run:** with 32x32 the band error stays below 0.005
  (0.5 pp), and the remaining error sits at the kinks.
- **Reproduce** with a fresh output directory:

  ```bash
  uv run python -m tp_final_rl.band_cloning clone --workers 4 --output-dir runs/2026-12-06_band_cloning
  uv run python -m tp_final_rl.band_cloning clone --hidden-units 32 --workers 12 --output-dir runs/2026-12-06_band_cloning_32x32
  ```

- **Change of plan:** the full sweep, widest networks first, ran on a loaded machine and would
  not reach 32x32 before the submission. The twelve 32x32 runs were launched separately from
  the same commit, into `runs/2026-12-06_band_cloning_32x32`. The full sweep finished later;
  its twelve 32x32 runs give exactly the same three measures as the separate ones, so the table
  shows them once.
- **Result:** Gaps in percentage points, mean ± standard deviation over the three seeds (band
  error per seed 11 / 22 / 33 in brackets). Every run stopped at the 15,000-iteration cap.

  | Network | Cost  | Band error                       | Largest gap | Near the edges | Seconds |
  | ------- | ----- | -------------------------------- | ----------- | -------------- | ------- |
  | 32x32   | 0.1%  | 0.06 ± 0.01 (0.08 / 0.05 / 0.06) | 0.26 ± 0.01 | 0.10 ± 0.01    | 126     |
  | 32x32   | 0.25% | 0.08 ± 0.02 (0.06 / 0.07 / 0.10) | 1.00 ± 0.04 | 0.52 ± 0.01    | 126     |
  | 32x32   | 0.5%  | 0.15 ± 0.02 (0.17 / 0.14 / 0.13) | 1.60 ± 0.05 | 0.85 ± 0.02    | 136     |
  | 32x32   | 1%    | 0.22 ± 0.06 (0.18 / 0.17 / 0.32) | 2.37 ± 0.39 | 0.78 ± 0.09    | 145     |
  | 64x64   | 0.1%  | 0.06 ± 0.02 (0.05 / 0.04 / 0.09) | 0.30 ± 0.09 | 0.11 ± 0.01    | 184     |
  | 64x64   | 0.25% | 0.09 ± 0.01 (0.09 / 0.07 / 0.10) | 0.91 ± 0.05 | 0.56 ± 0.01    | 203     |
  | 64x64   | 0.5%  | 0.30 ± 0.12 (0.13 / 0.42 / 0.36) | 1.60 ± 0.21 | 0.85 ± 0.05    | 160     |
  | 64x64   | 1%    | 0.19 ± 0.02 (0.20 / 0.20 / 0.16) | 2.19 ± 0.21 | 0.76 ± 0.09    | 134     |
  | 128x128 | 0.1%  | 0.05 ± 0.03 (0.04 / 0.08 / 0.03) | 0.25 ± 0.02 | 0.10 ± 0.01    | 602     |
  | 128x128 | 0.25% | 0.11 ± 0.03 (0.16 / 0.09 / 0.09) | 0.98 ± 0.11 | 0.57 ± 0.02    | 597     |
  | 128x128 | 0.5%  | 0.28 ± 0.21 (0.15 / 0.57 / 0.12) | 1.99 ± 0.44 | 0.84 ± 0.09    | 598     |
  | 128x128 | 1%    | 0.32 ± 0.08 (0.35 / 0.20 / 0.40) | 2.14 ± 0.05 | 0.66 ± 0.04    | 576     |

  Seconds are per run on one CPU thread while other sweeps loaded the machine, from the
  separate run for 32x32 (twelve processes) and from the full sweep (four) for the rest.

- **Conclusion:** The prediction holds for 32x32: the band error is below 0.5 pp at every cost
  and seed (at most 0.32 pp), against 10.5 to 26.9 pp for the final PPO policies at 0.5% in
  `2026-12-06_band_ppo_costs_lr_decay`, and the gap near the edges is two to seven times the
  mean gap. The largest gap, up to 2.4 pp, has not been
  located; that it sits at a kink is likely but unchecked. The 32x32 network can represent the
  band, so PPO's error comes from the learning signal, not from the architecture. Neither 64x64 nor
  128x128 is better within the same budget, so the comparison across widths measures the fit within a
  fixed number of iterations, not pure capacity: wider networks may need more iterations. The
  regression is the best fit, not what reinforcement learning can reach.

### 2026-12-06_band_cloning_ppo

- **Commit:** `173816c`. **Pull request:** [#10](https://github.com/jleonalderete/tp-final-rl/pull/10). **Not run yet.**
- **Goal:** Find out whether PPO keeps the band when it starts on it, to tell "PPO doesn't find
  the band" apart from "PPO doesn't keep it".
- **Configuration:** Cost 0.5%, seeds 11, 22, and 33. The actor starts from the 32x32 network
  cloned with the same seed in `2026-12-06_band_cloning`; the critic starts untrained. First
  only the critic trains, with the actor and its noise frozen, in chunks of 19,200 steps, until
  its squared error on the latest rollout has not dropped by 5% from its best value in 3 chunks
  in a row, or after 50 chunks; the steps used are saved in each run's `warmup.json`. Then PPO
  with the settings of `2026-12-05_band_ppo_hpo`, the learning rate falling linearly to zero,
  for 2M steps. Initial noise 0.286, as in those settings, and 0.05. Band error at 20
  checkpoints, the first one right after the warm-up, before any PPO update.
- **Prediction, written before the run:** with noise 0.286 the agent drifts away from the band,
  and with 0.05 it drifts less. If both stay close, PPO's problem is finding the band, not
  keeping it.
- **Reproduce** with a fresh output directory:

  ```bash
  uv run python -m tp_final_rl.band_cloning continue --clone-dir runs/2026-12-06_band_cloning --settings runs/2026-12-05_band_ppo_hpo/best.json --workers 6 --output-dir runs/2026-12-06_band_cloning_ppo
  ```

- **Result:** not run yet.
- **Conclusion:** not run yet.

### 2026-12-06_discrete_value_agents

- **Author:** Joaquín León Alderete, run by Claude Code.
- **Commit:** `58ba751`, clean at launch; `aggregate` from `e331c40`, which only adds
  provisional summaries of unfinished runs. Pull request: [#11](https://github.com/jleonalderete/tp-final-rl/pull/11).
- **Goal:** Does a value-based agent with "no trade" as an explicit action learn the no-trade
  band better than SAC and PPO with a continuous action?
- **Configuration:** `MONTHLY_TEN_YEARS` (monthly steps, 120 decisions, fraction up to 200%,
  mu 4%, r 2%, sigma 20%), random initial fraction in [0, 2], and the control variate, as in the
  SAC and PPO cost runs. The observation is the risky fraction and the remaining time. Two action
  sets wrap the environment without touching its dynamics:
  - **A, target:** 81 target fractions, 0% to 200% in steps of 2.5 points.
  - **B, relative:** no trade, or buy or sell 1, 2.5, 5, 10, or 25 points, clipped to [0, 2].

  DQN (stable-baselines3) and QR-DQN (sb3-contrib) with two hidden layers of 32 units and
  gamma 1. The environment terminates at the horizon and observes the remaining time, so the
  last step does not bootstrap, as with SAC. Library defaults otherwise, plus two choices: the
  training reward is multiplied by 1,000 as in the SAC runs, and QR-DQN uses 50 quantiles
  instead of 200, because 200 makes a CPU run about 12 times slower. Costs 0, 0.1%, 0.5%, and 1%
  per side; seeds 11, 22, 33, 44, 55; 500,000 decisions per run; 80 runs.

- **Evaluation:** Every 25,000 decisions and at the end, on the deterministic policy:
  - band error: mean absolute gap between the agent's target and the exact `dp.solve_band`
    policy, over 81 fractions in [0, 2] and every sixth step of the first 108;
  - near-band error: the same, only for states within 20 points of the band, since B cannot
    reach the band from far away in one step;
  - inaction: share of fractions on a 0.5-point grid inside the exact first-step band where the
    target moves at most 0.5 points. For B this is the share where it picks "no trade";
  - reversal variation: how much the target goes back and forth between neighboring fractions,
    zero for the exact band or any monotone policy;
  - log-growth gap against the exact band on 512 shared paths, with a paired 95% interval;
  - without costs, the mean absolute gap to Merton's 50%.
- **Predictions, recorded before the run:**
  1. B beats A on inaction inside the band.
  2. A shows erratic targets between neighboring states (higher reversal variation than B).
  3. QR-DQN varies less across seeds than DQN.
- **Known limitations:** B cannot jump to any fraction in one step, so the comparison with the
  exact band holds inside and near the band, not from the extremes. A's resolution is 2.5 points
  and B's is 1 point; with the 0.5-point inaction tolerance, A can hold on at most about 60% of
  the inaction grid, so prediction 1 is partly built in. No hyperparameter search. DQN and
  QR-DQN keep their different default exploration schedules (QR-DQN explores for 0.5% of
  training, DQN for 10%), which also affects prediction 3.
- **Reproduce** in a fresh output directory:

  ```bash
  uv run python -m tp_final_rl.train_discrete sweep --workers 24 --output-dir runs/2026-12-06_discrete_value_agents
  uv run python -m tp_final_rl.train_discrete aggregate --sweep-dir runs/2026-12-06_discrete_value_agents
  ```

- **Run:** Launched at 22:34 with 24 processes, QR-DQN first. The coordinator paused all workers
  at 22:43–22:45 and 22:49–23:01 to let another sweep finish; this changed wall time only. All 80
  runs completed at 23:51, none failed. Means ± standard deviation across 5 seeds, final scores:

  | Cost | Actions | Algorithm | Band error  | Near-band error | Inaction | Gap vs band (bp) |
  | ---- | ------- | --------- | ----------- | --------------- | -------- | ---------------- |
  | 0    | B       | DQN       | 0.44 ± 0.01 | 0.09 ± 0.01     | –        | 52 ± 36          |
  | 0    | B       | QR-DQN    | 0.49 ± 0.03 | 0.15 ± 0.07     | –        | 185 ± 145        |
  | 0    | A       | DQN       | 0.19 ± 0.12 | 0.21 ± 0.12     | –        | 130 ± 132        |
  | 0    | A       | QR-DQN    | 0.16 ± 0.07 | 0.18 ± 0.11     | –        | 108 ± 102        |
  | 0.1% | B       | DQN       | 0.42 ± 0.01 | 0.07 ± 0.02     | 11 ± 24% | 38 ± 17          |
  | 0.1% | B       | QR-DQN    | 0.47 ± 0.03 | 0.15 ± 0.09     | 0 ± 0%   | 218 ± 188        |
  | 0.1% | A       | DQN       | 0.17 ± 0.03 | 0.12 ± 0.06     | 4 ± 9%   | 18 ± 37          |
  | 0.1% | A       | QR-DQN    | 0.16 ± 0.09 | 0.16 ± 0.12     | 4 ± 9%   | 112 ± 112        |
  | 0.5% | B       | DQN       | 0.41 ± 0.01 | 0.06 ± 0.01     | 1 ± 2%   | 24 ± 21          |
  | 0.5% | B       | QR-DQN    | 0.45 ± 0.01 | 0.09 ± 0.03     | 0 ± 0%   | 310 ± 100        |
  | 0.5% | A       | DQN       | 0.20 ± 0.03 | 0.08 ± 0.02     | 6 ± 6%   | 50 ± 29          |
  | 0.5% | A       | QR-DQN    | 0.32 ± 0.21 | 0.30 ± 0.26     | 4 ± 6%   | 379 ± 450        |
  | 1%   | B       | DQN       | 0.39 ± 0.01 | 0.06 ± 0.00     | 84 ± 31% | −9 ± 19          |
  | 1%   | B       | QR-DQN    | 0.43 ± 0.02 | 0.07 ± 0.01     | 20 ± 45% | 297 ± 186        |
  | 1%   | A       | DQN       | 0.25 ± 0.04 | 0.11 ± 0.06     | 5 ± 4%   | 115 ± 40         |
  | 1%   | A       | QR-DQN    | 0.30 ± 0.21 | 0.30 ± 0.25     | 3 ± 4%   | 429 ± 453        |

  Merton error without costs equals the band error of the zero-cost rows. B's full-grid band
  error stays near 0.4 because it cannot reach the band from the extremes in one step. Full
  scores and per-run growth intervals are in `summary.csv` and each run's `metrics.csv`.

- **Predictions:**
  1. Held only for DQN at 1% (84% against 5%). At 0.1% and 0.5%, and for QR-DQN at every cost,
     B did not hold more than A.
  2. Did not hold: A's reversal variation was 0.01–0.35 and B's 0.30–0.83.
  3. Did not hold: QR-DQN varied more across seeds than DQN in most groups, for example band
     error 0.32 ± 0.21 against 0.20 ± 0.03 for A at 0.5%.
- **Comparison with SAC and PPO** (three seeds, same evaluation paths): initial inaction at 0.1% /
  0.5% / 1% was 0 / 64 / 85% for SAC and 11 / 5 / 0% for PPO, against 11 / 1 / 84% for DQN with B.
  Benchmark-minus-agent growth was 14 / 22 / 5 bp for SAC and 5 / 44 / 5 bp for PPO, against
  38 / 24 / −9 bp for DQN with B.
- **Conclusion:** DQN with an explicit "no trade" action learns the band near it (near-band error
  6–7 pp at 0.5% and 1%) and matches SAC's inaction and growth at 1%, but not its widening at
  0.5%. QR-DQN with default exploration was worse and less stable than DQN on every measure. None
  of the three predictions held as stated.
