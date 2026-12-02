# 12 Control as inference

T22 · Refs: CS 285 L19 · Prev [11](11-offline-rl.md) · Next [13](13-inverse-rl-rlhf.md) ·
[index](README.md)

## Core

- Review: entropy $`\mathcal H(p)=-E[\log p]`$; $`D_{KL}(q\|p)=E_q[\log q-\log p]`$; maximum
  likelihood; variational inference (fit a tractable q to an intractable posterior through the
  ELBO); the VAE objective.
- Motivation: human behavior is near-optimal and stochastic, the same task is done in different
  ways, and the reward may be slightly wrong. We want a model where suboptimal behavior is
  possible but less likely.
- Optimality variables: binary $`\mathcal O_t`$ with $`p(\mathcal O_t|s_t,a_t)=\exp(r(s_t,a_t))`$,
  r ≤ 0. Then $`p(\tau|\mathcal O_{1:T})\propto p(\tau)\exp(\sum_tr(s_t,a_t))`$: the best
  trajectory is the most likely and worse ones are exponentially less likely.
- Backward messages:
  $`\beta_t(s_t,a_t)=p(\mathcal O_{t:T}|s_t,a_t)=p(\mathcal O_t|s_t,a_t)E_{s_{t+1}}[\beta_{t+1}(s_{t+1})]`$,
  $`\beta_t(s_t)=E_{a_t}[\beta_t(s_t,a_t)]`$. In logs, $`V=\log\beta_t(s)`$ and
  $`Q=\log\beta_t(s,a)`$: $`V(s)=\log\int\exp Q(s,a)\,da`$ (a soft max) and
  $`Q(s,a)=r+\log E[\exp V(s')]`$.
- Policy: $`\pi(a|s)=\beta_t(s,a)/\beta_t(s)=\exp(Q-V)=\exp(A)`$, or
  $`\exp(\frac1\alpha(Q-V))`$ with a temperature. Forward messages
  $`\alpha_t(s_t)=p(s_t|\mathcal O_{1:t-1})`$; state marginals
  $`p(s_t|\mathcal O_{1:T})\propto\beta_t(s_t)\alpha_t(s_t)`$.
- The catch: $`\log E[\exp V(s')]`$ is optimistic. Exact inference also conditions the dynamics on
  optimality, as if transitions were lucky, so it chases rare high rewards. The fix is
  variational: $`q(\tau)=p(s_1)\prod_tp(s_{t+1}|s_t,a_t)q(a_t|s_t)`$ with the true dynamics. The
  ELBO becomes $`\sum_tE_q[r(s_t,a_t)+\mathcal H(q(\cdot|s_t))]`$, maximum-entropy RL, with the
  ordinary backup $`Q=r+\gamma E[V(s')]`$ and a soft V.
- Algorithms: soft value iteration ($`Q\leftarrow r+\gamma E[V(s')]`$,
  $`V\leftarrow\mathrm{softmax}_aQ`$), soft Q-learning (target
  $`r+\gamma\,\mathrm{softmax}_{a'}Q(s',a')`$, policy $`\exp(Q-V)`$), entropy-regularized PG (reward
  $`r-\log\pi`$), and SAC ([07](07-advanced-ac.md)).
- Benefits: exploration, no early determinism, ties broken evenly among equally good actions,
  policies that finetune better to similar tasks, a model of human behavior, and the basis of
  MaxEnt IRL ([13](13-inverse-rl-rlhf.md)).

## Exam angle

- What the optimality variable models, why exact inference is optimistic, and how the
  variational view yields max-entropy RL and SAC.

## Slide caveats

- T22 p11 initializes $`\beta_T(s_T)=r(s_T,a_T)`$; it is
  $`p(\mathcal O_T|s_T,a_T)=\exp(r(s_T,a_T))`$. The red "!" on that slide flags the optimistic
  backup.

## Project

- Entropy bonuses (SAC's α, PPO's entropy coefficient) are this framework in practice. Here they
  cost return without costs, $`\frac12\sigma^2\mathrm{Var}(a)`$ of log-growth per year, and they
  cause trading with costs.
