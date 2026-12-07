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
- **Commit:** recorded at launch.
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
