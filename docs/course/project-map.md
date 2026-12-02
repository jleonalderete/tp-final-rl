# Course to project map

How the course applies to the Merton project: the course concept behind each decision, the
options it suggests, and the checks that keep us aligned with what was taught and graded. The
decisions themselves are the group's. Scope: [assignment](../assignment.md),
[proposal](../proposal.md). · [index](README.md)

## Formulation

- **Markov state** ([01](01-foundations.md), [14](14-sequence-models.md)). Without costs, returns
  are i.i.d. and log utility is myopic, so π\* is constant and needs no state. With proportional
  costs the optimal action depends on the pre-trade fraction, which must be observed. With a
  finite horizon the optimal band also depends on time-to-go, so observe it too.
- **Horizon, truncation, discount** ([01](01-foundations.md), [04](04-actor-critic.md)). The
  log-returns add up to log terminal wealth, so a finite horizon with γ = 1 is the objective
  itself; γ < 1 changes it once costs link decisions across time. If episodes are cut by a time
  limit that isn't part of the problem, bootstrap from the last state (truncation) instead of
  treating it as terminal ("Time Limits in RL", a suggested topic).
- **Reward** ([13](13-inverse-rl-rlhf.md)). The log-return is dense and exact; no shaping. Only
  potential-based shaping, $`\gamma\Phi(s')-\Phi(s)`$, would preserve the optimal policy (Ng et al.
  1999, another suggested topic; TP2 used it on MountainCar).
- **Action** ([05](05-value-methods.md), [07](07-advanced-ac.md)). A continuous fraction, as a
  target fraction (simple, but "don't trade" means hitting the current fraction exactly) or as a
  trade size (0 means no trade, but the policy must learn its target as a function of the
  state). The bounds must contain π\* well inside, since tanh squashing distorts near the edges.
  Value-based methods need a grid, whose spacing caps the precision.
- **Policy class** ([03](03-policy-gradient.md), [12](12-control-as-inference.md)). Gaussian. The
  score scales as 1/σ, so σ (fixed, state-independent, or learned) sets both exploration and
  gradient noise. Evaluate the mean action: a stochastic policy pays for its noise,
  $`\frac12\sigma^2\mathrm{Var}(a)`$ of log-growth per year without costs, and in trades with them.

## Algorithm options

| Option               | Files  | For                                | Against                   |
| -------------------- | ------ | ---------------------------------- | ------------------------- |
| REINFORCE + baseline | 03, 04 | unbiased; our TP1 code             | variance vs a tiny signal |
| PPO with GAE         | 06     | stable; standard for Gaussians     | on-policy; many knobs     |
| SAC                  | 07, 12 | off-policy, sample efficient       | noisy actions mean trades |
| TD3 or DDPG          | 07     | deterministic actor, like the band | hyperparameter-sensitive  |
| DQN on a grid        | 05     | value-based contrast               | the grid limits precision |
| Dynamic programming  | 05, 09 | exact benchmark, discrete problem  | needs the model; not RL   |

Simulated samples are cheap, so on-policy sample inefficiency matters less than variance and
stability ([16](16-open-problems.md)). The calendar's original final project was "TP Final PPO".

## Validation aligned with the course

What the TPs required and their feedback rewarded ([assessments](assessments.md)):

1. Probe environments before the real one (TP1, TP2, the "Debugging RL" reading). Candidates:
   a one-step episode with known π\* (the gradient alone); μ = r (π\* = 0); σ → 0 with μ > r
   (optimum at the upper bound); with costs, start at π\* (optimal: never trade); with costs,
   start far outside (trade to the band's edge, not to π\*).
2. Reference lines in every return plot: random policy, all cash (π = 0), all risky (π = 1),
   Merton's π\*, and with costs buy-and-hold and the theoretical band policy.
3. At least 3 seeds with a mean line and a shaded spread (TP2's rule); 5 when differences are
   small (our TP2 lesson).
4. The learned mean action against π\* over training: it must reach π\* and stay there (TP2
   feedback). A best checkpoint alone didn't convince them.
5. The critic: plot and interpret its loss (TP1 feedback), and compare V with the analytic value
   ([04](04-actor-critic.md)).
6. Variance-reduction ablations: baseline, GAE λ, γ, batch size ([03](03-policy-gradient.md),
   [04](04-actor-critic.md)).
7. Exploration: noise scale, entropy coefficient, gSDE, and the trading they cause
   ([08](08-exploration.md)).
8. The band: the action as a function of the pre-trade fraction (flat inside means no trade),
   its edges against cost on log-log axes (slope 1/3 predicted, [proposal](../proposal.md)), and
   a DP solution of the same discrete problem as the benchmark ([09](09-optimal-control.md)).
9. Cost in samples and in wall time, on the same machine (TP2 part 3).
10. If the policy is conditioned on (μ, σ, cost): held-out parameter values
    ([15](15-transfer-meta.md)).

## Diagnosis vocabulary from the course

Hypotheses for the diagnostic case come naturally from these:

- Variance vs bias: noisy Monte Carlo gradients; critic bias through bootstrapping
  ([03](03-policy-gradient.md), [04](04-actor-critic.md)).
- Ill-conditioning: parameters with very different sensitivities, such as the mean and the
  log-std; natural gradient and trust regions ([03](03-policy-gradient.md),
  [06](06-advanced-pg.md)).
- Entropy or σ collapsing early, so exploration stops ([06](06-advanced-pg.md),
  [07](07-advanced-ac.md), [12](12-control-as-inference.md)).
- Moving targets and overestimation in critics ([05](05-value-methods.md),
  [07](07-advanced-ac.md)).
- A non-Markov observation or a mishandled time limit ([14](14-sequence-models.md)).
- Distribution shift between training and evaluation states ([02](02-imitation.md),
  [10](10-model-based.md), [11](11-offline-rl.md)).
- Credit assignment over the horizon, with γ as its knob ([03](03-policy-gradient.md)).

## Reading: RL tips and tricks (RLVS 2021) [reading]

The calendar's T21 reading, by Stable-Baselines3's author; summarized from memory, so check the
original before citing it:

- Start from library defaults, use several seeds, and tune with automated search only later.
- Normalize observations; rescale continuous actions to [-1, 1].
- Evaluate on a separate environment with deterministic actions.
- Handle time limits: add a time feature or bootstrap on truncation.
- Test custom environments on simple cases with known answers first.
- Continuous actions on one process: SAC or TD3; many parallel environments: PPO or A2C.

## Oral defense

It covers the report, the diagnostic case, and T17-T26. Questions that tie them together:

- Why is π\* constant without costs, and why a band with them? Log utility is myopic; with costs
  the HJB becomes a free-boundary problem ([09](09-optimal-control.md)).
- Why RL when there's a formula? The formula validates the method; the band has no simple closed
  form; the method extends where formulas don't.
- Is the state Markov? What about time? ([14](14-sequence-models.md))
- Why this algorithm, on- vs off-policy ([06](06-advanced-pg.md), [07](07-advanced-ac.md),
  [16](16-open-problems.md)).
- The bias and variance of the advantage estimator; λ and γ ([04](04-actor-critic.md)).
- What entropy regularization means and costs here ([12](12-control-as-inference.md)).
- The model is known, so why not plan? MPC, DP, Dyna ([09](09-optimal-control.md),
  [10](10-model-based.md)).
- Is a historical backtest offline RL? Prices are exogenous at our size, so there is no
  action-induced shift; the limits are one path and non-stationarity ([11](11-offline-rl.md)).
- How would one policy cover other μ, σ, or costs? Domain randomization and a contextual policy
  ([15](15-transfer-meta.md)).
