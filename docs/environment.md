# Portfolio environment

## Status and objective

The environment allocates wealth between one risky asset and one risk-free asset. Its
objective is expected logarithmic terminal wealth over a finite horizon. The initial,
cost-free specification was accepted with Santino on 2026-11-15 for Sprint 1; its alternatives
are recorded in [the sprint plan](sprint-01.md). Proportional transaction costs, leverage, and
an exact dynamic-programming benchmark were added on 2026-12-05.

The default configuration is the original one: daily steps over one year, no costs, and no
leverage. The cost experiments use monthly steps over ten years, described
[below](#configurations-for-the-experiments).

## Parameters and units

| Parameter              | Symbol  | Default   | Meaning                                         |
| ---------------------- | ------- | --------- | ----------------------------------------------- |
| Time step              | `dt`    | `1 / 365` | Years per step                                  |
| Episode length         | `H`     | `365`     | Decisions and transitions per episode           |
| Risky drift            | `mu`    | `0.04`    | Annual GBM drift                                |
| Risk-free rate         | `r`     | `0.02`    | Annual continuously compounded rate             |
| Risky volatility       | `sigma` | `0.20`    | Annualized volatility                           |
| Initial wealth         | `W_0`   | `1.0`     | Normalized wealth units                         |
| Initial risky fraction | `x_0`   | `0.0`     | All initial wealth is risk-free                 |
| Transaction cost       | `c`     | `0.0`     | Cost per side, per unit of risky value traded   |
| Largest target         | `a_max` | `1.0`     | Values above one borrow at `r`                  |
| Random initial state   |         | off       | Draw `x_0 ~ U[0, a_max]` at every reset         |
| Control variate        |         | off       | Remove the market shock's zero-mean reward term |

These are synthetic validation parameters, fixed during and across episodes. A year has 365
calendar days, without a trading-day calendar adjustment.

## Market dynamics

Let `S_t` and `B_t` denote the risky and risk-free prices at the start of step `t`. For
independent standard normal shocks `z_t`, their gross growth factors over a step are

```math
G^S_t = \frac{S_{t+1}}{S_t}
      = \exp\left[\left(\mu-\frac{\sigma^2}{2}\right)\Delta t
                   +\sigma\sqrt{\Delta t}\,z_t\right],
\qquad
G^B = \frac{B_{t+1}}{B_t} = \exp(r\Delta t).
```

This is the exact GBM transition at the observation times. Here `mu` is the drift of the price
process: expected risky gross growth is `exp(mu * dt)`, whereas expected risky log growth per
step is `(mu - sigma**2 / 2) * dt`. Market shocks are independent of the agent's action. There
is no market impact, short selling, external cash flow, or consumption. Borrowing, when
`a_max > 1`, costs the same rate `r` that cash earns.

## State, observation, and action

Internally track wealth `W_t`, the risky fraction before trading `x_t`, and elapsed steps `t`.
The observation is the two-element vector

```math
o_t = \left(x_t,\frac{H-t}{H}\right).
```

With costs, both components are needed for the problem to be Markov: trading costs depend on
where the portfolio is, and the optimal band changes as the horizon approaches. Wealth is
omitted because the log reward and proportional costs make the problem invariant to its scale.

The action `a_t` is a continuous target risky fraction in `[0, a_max]`, a one-element `Box`
array. The rest, `1 - a_t`, is held in the risk-free asset; it is negative when borrowing. An
action of `0.6` means a 60% risky target after trading and before the step's returns.

The observed fraction lies in `[0, 1]` when `a_max <= 1`. With leverage a loss raises it: at
`a_t = 2`, a 10% risky loss leaves `x_{t+1} ≈ 2.25`. There is no honest finite bound, so the
observation space's upper bound for `x` is infinite when `a_max > 1`.

## Order of events and accounting

For each step `t = 0, ..., H - 1`:

1. Observe the portfolio before trading and choose target `a_t`.
2. Trade to `a_t` at the current prices and pay the cost from cash.
3. Draw the step's market shock and apply the growth factors to both holdings.
4. Calculate the next wealth, risky fraction, reward, and remaining time.

### Proportional costs

Buying risky value `B` costs `c B`, and selling `S` costs `c S`. The cost is paid from cash, so
the risky fraction right after trading is exactly `a_t`. Buying when `a_t > x_t` means
`B = a_t W'_t - x_t W_t` and `W'_t = W_t - c B`, so

```math
\frac{W'_t}{W_t} = \frac{1 + c\,s_t x_t}{1 + c\,s_t a_t},
\qquad s_t = \operatorname{sign}(a_t - x_t),
```

where selling flips the sign of `c`. Holding the current fraction costs nothing. This exact,
self-financing accounting is the convention of Davis and Norman (1990). The configuration
requires `c * a_max < 1`, so selling to any target leaves positive wealth.

### Transition

```math
G^W_t = a_t G^S_t + (1-a_t)G^B,
\qquad
W_{t+1} = W'_t G^W_t,
\qquad
x_{t+1} = \frac{a_t G^S_t}{G^W_t}.
```

The agent chooses its action before observing `z_t` or the step's returns.

### Worked one-day example

Start with wealth `1`, no risky holdings, no cost, and choose `a_t = 0.6`. Suppose the realized
risky gross daily growth is `1.01`; safe gross daily growth is `exp(0.02 / 365)`.

| Quantity after returns | Value, rounded |
| ---------------------- | -------------- |
| Risky holdings         | `0.6060000000` |
| Safe holdings          | `0.4000219184` |
| Total wealth           | `1.0060219184` |
| Risky fraction         | `0.6023725616` |
| Log reward             | `0.0060038591` |

With `c = 1%` and an initial fraction of `0.2`, the same trade first multiplies wealth by
`1.002 / 1.006 ≈ 0.996024`, and every quantity after returns scales by that factor.

### Leveraged ruin

With `a_t > 1`, a large enough risky loss makes `G^W_t` nonpositive. At `a_t = 2` that takes a
loss above 50% in one step: a shock near `-12` at monthly steps and `sigma = 0.20`, with
probability around `1e-33`. The environment raises `FloatingPointError` and preserves its state
instead of modeling ruin, because terminating with an arbitrary penalty would change the
optimum.

## Reward and episode boundary

The reward is the log wealth ratio, which includes the cost paid in the step:

```math
R_t = \log\frac{W_{t+1}}{W_t} = \log\frac{W'_t}{W_t} + \log G^W_t,
\qquad
\sum_{t=0}^{H-1}R_t = \log\frac{W_H}{W_0}.
```

The objective is `E[sum(R_t)]`, undiscounted, with the same optimizer as `E[log(W_H)]`. The
`H`-th transition sets `terminated=True` and `truncated=False`. Terminal wealth is the market
value of both holdings, without charging a final liquidation. Charging it would add a second
boundary effect: near the end, buying stops paying off.

### Control variate

With `control_variate=True` each reward becomes

```math
\tilde R_t = R_t - a_t\,\sigma\sqrt{\Delta t}\,z_t .
```

The subtracted term has zero mean given the state and action, so expected rewards, `Q*`, and
the optimal policy are unchanged, with or without costs. It removes most of the market noise
in the reward, which does not depend on what the agent does: at `a_t = 0.5` and monthly steps
the reward's standard deviation drops more than twentyfold. Wealth in `info` is always the real
one, so evaluation reports realized log growth.

## Reset, randomness, and diagnostics

`reset` restores wealth to `W_0`, the risky fraction to `x_0`, and elapsed steps to `0`. With
`random_initial_fraction=True` the initial fraction is drawn from `U[0, a_max]` instead. This
is meant for training with costs: starting always at zero, the agent rarely sees states on the
far side of the band and cannot learn that edge. The optimum is unchanged, because the optimal
policy is optimal from every state. Evaluation uses fixed initial fractions.

Randomness comes from the environment's seeded `numpy.random.Generator`, initialized through
Gymnasium's reset interface. Repeating the seed and action sequence reproduces the trajectory.
Resetting without a new seed continues the generator's sequence.

Each step's `info` contains `wealth`, `risky_fraction`, `elapsed_days` (elapsed steps, kept
under this name for compatibility), `target_fraction`, `risky_growth`, `safe_growth`,
`portfolio_growth` (the market growth `G^W_t`, after costs), `cost` (wealth paid in costs),
`turnover` (`|a_t - x_t|`), and `shock` (`z_t`). Reset diagnostics contain only the first
three fields.

The environment rejects malformed, non-finite, or out-of-range actions rather than clipping
them. Configuration validation requires finite parameters, positive `dt`, initial wealth, and
`a_max`, a positive integer horizon, nonnegative volatility, an initial fraction in
`[0, a_max]`, and `0 <= c * a_max < 1`.

## Configurations for the experiments

`tp_final_rl.env` exposes the settings shared by the cost experiments:

| Name                          | Setting                                        | Merton fraction |
| ----------------------------- | ---------------------------------------------- | --------------- |
| `MONTHLY_TEN_YEARS`           | `dt = 1/12`, `H = 120`, `a_max = 2`            | 0.5             |
| `LEVERAGED_MONTHLY_TEN_YEARS` | Same, with `mu = 0.08`, so the optimum borrows | 1.5             |
| `COST_LEVELS`                 | `c` in {0, 0.1%, 0.25%, 0.5%, 1%} per side     |                 |

Monthly steps over ten years replace daily steps over one year for two reasons:

- **Signal per step.** The return of an action relative to market noise scales with
  `sigma * sqrt(dt)`, about 5.5 times larger at monthly steps. Telling a 45% allocation from 50%
  apart needs about 480 thousand monthly steps instead of 14.6 million daily ones.
- **Boundary effect.** Over a one-year horizon the end of the episode dominates: at `c = 1%`
  the exact half-width at the start is 0.256 instead of the theoretical 0.098, and at `c = 2%`
  trading never pays. Over ten years the band at the start matches the asymptotic theory.

## Dynamic-programming benchmark

`tp_final_rl.dp.solve_band` solves the same discrete problem exactly by backward induction,
written independently of the environment so that their agreement checks both. Write `J_t(a)`
for the expected value of ending the trade at fraction `a`: the step's expected log market
growth plus the optimal value at the next step. A purchase to `a` is worth
`log(1 + c x) + J_t(a) - log(1 + c a)`, whose maximizer does not depend on `x`; the same holds
for sales. Those two targets are the band's edges: buy up to the lower edge, sell down to the
upper one, and do nothing in between. The expectation uses 41-node Gauss-Hermite quadrature
and `J_t` is computed on a grid of 2001 targets in `[0, a_max]`, so edges are resolved to 0.001
with `a_max = 2`. The whole ten-year solve takes a few hundredths of a second.

Band at the start of the episode in `MONTHLY_TEN_YEARS`, against the leading-order
half-width of Gerhold et al. (2014), `(3/2 * pi**2 * (1 - pi)**2 * c)**(1/3)` for a cost `c`
per side:

| Cost per side | Exact band     | Gerhold        |
| ------------- | -------------- | -------------- |
| 0             | [0.500, 0.500] | [0.500, 0.500] |
| 0.1%          | [0.463, 0.537] | [0.455, 0.545] |
| 0.25%         | [0.447, 0.553] | [0.438, 0.562] |
| 0.5%          | [0.430, 0.570] | [0.422, 0.578] |
| 1%            | [0.410, 0.591] | [0.402, 0.598] |

The band widens towards the horizon, because a trade has less time to pay off its cost.

Playing the exact band policy in the environment reproduces the benchmark: at `c = 1%`, from
`x_0 = 0.5`, 20,000 episodes give a mean terminal log growth of 0.24848 against the exact
0.24852, 0.02 standard errors apart. Over ten years the band beats rebalancing to 0.5 every
month by 0.0121 in log growth. It beats never trading from `x_0 = 0.5` by only 0.0006, which
tells how weak the signal for learning the band edges is.

## Validation

`uv run pytest` checks:

- **Accounting:** conservation without returns, deterministic all-cash and all-risky paths,
  fraction drift, reward telescoping, reproducibility, action and configuration validation,
  exactly `H` transitions, and Gymnasium's environment checker.
- **Costs:** closed-form buy, sell, and leveraged examples, the cost equal to `c` times the
  value traded, holding paying nothing and matching the cost-free path, costs lowering wealth
  on shared shocks, leveraged ruin preserving the state, the random initial fraction, and the
  control variate's exact form and noise reduction.
- **Benchmark:** the band collapsing to Merton without costs, containing it and widening with
  the cost and towards the horizon, matching Gerhold within 0.015, and beating every grid
  trade by brute force. Played in the environment, the band reproduces the exact value within
  three standard errors and beats both baselines in paired comparisons on shared shocks.

## Using the implementation

Run a seeded episode of the exact band policy at a 0.5% cost:

```python
import math
from dataclasses import replace

import numpy as np

from tp_final_rl.dp import solve_band
from tp_final_rl.env import MONTHLY_TEN_YEARS, PortfolioEnv

config = replace(MONTHLY_TEN_YEARS, cost=0.005)
band = solve_band(config)
env = PortfolioEnv(config)
observation, info = env.reset(seed=42)
rewards = []
for step in range(config.horizon):
    action = np.array([band.policy(step, observation[0])])
    observation, reward, terminated, truncated, info = env.step(action)
    rewards.append(reward)
print(info["wealth"], math.fsum(rewards), band.value(0, 0.0))
env.close()
```

The [benchmark command](../README.md#reproduce-the-cost-free-benchmark) compares fixed policies
on shared cost-free trajectories. The
[experiment log](experiment-log.md#2026-12-02_merton_baseline) records its first run.
