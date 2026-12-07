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

### 2026-12-06_discrete_value_agents

- **Author:** Joaquín León Alderete, run by Claude Code.
- **Commit:** `58ba751`, clean at launch; `aggregate` from `e331c40`, which only adds
  provisional summaries of unfinished runs. Pull request: to be linked.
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
