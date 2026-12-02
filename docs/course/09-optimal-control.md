# 09 Optimal control and planning

T17, P9 (convergence of value iteration), the program's HJB item · Refs: CS 285 L10, Sutton &
Barto ch. 4 · Prev [08](08-exploration.md) · Next [10](10-model-based.md) · [index](README.md)

## Core

- Why pretend we know nothing about the environment? Many dynamics follow simple physics, and
  control theory exploits them. The model needn't be exact: system identification gets its
  parameters.
- Deterministic, known model: plan the whole sequence,
  $`a_{1:T}=\arg\max\sum_tr(s_t,a_t)`$ subject to $`s_{t+1}=f(s_t,a_t)`$.
- Stochastic dynamics: an open-loop plan ignores what is revealed later; a closed-loop policy
  $`\pi(a_t|s_t)`$ uses it. Middle ground: plan open-loop and replan every 1 to N steps, more often
  the less certain the model; that is MPC.
- Black-box planners: random shooting (sample action sequences, keep the best; very low
  dimension only) and the cross-entropy method (fit a distribution to the best sequences,
  resample, iterate). Simple, parallel, continuous; poor in high dimension and they don't use the
  information gathered.
- MCTS, for discrete actions: the full tree is exponential, so expand a few levels and estimate
  the leaves with rollouts of a default policy, repeating many times. Selection by UCT,
  $`\frac{Q(s_t)}{N(s_t)}+2C\sqrt{\frac{2\ln N(s_{t-1})}{N(s_t)}}`$ (Kocsis & Szepesvári 2006).
- Shooting (optimize only the actions) is unstable over long horizons: early actions dominate the
  outcome and late ones barely matter. Collocation optimizes states and actions together, with
  the dynamics as constraints, and is better conditioned.
- Known derivatives, linear dynamics, quadratic cost: LQR. Backward pass from T to 1,
  $`Q_t=C_t+F_t^TV_{t+1}F_t`$, $`q_t=c_t+F_t^TV_{t+1}f_t+F_t^Tv_{t+1}`$,
  $`K_t=-Q_{uu}^{-1}Q_{ux}`$, $`k_t=-Q_{uu}^{-1}q_u`$, then $`V_t`$ and $`v_t`$; forward pass with
  $`u_t=K_tx_t+k_t`$. Continuous time: $`u=-Kx`$, $`K=R^{-1}(B^TP+N^T)`$, with the Riccati equation
  $`A^TP+PA-(PB+N)R^{-1}(B^TP+N^T)+Q=-\dot P`$.
- Gaussian noise: the same controller stays optimal; by symmetry the mean path is the same.
- Nonlinear dynamics: iterative LQR (DDP): linearize the dynamics and quadratize the cost around
  the current trajectory, solve LQR on the deviations, update, repeat (Newton-like).
- HJB, in the program but not the slides: the continuous-time Bellman equation,
  $`-\partial_tV=\max_a\{r+\nabla_xV\cdot f+\frac12\mathrm{tr}(\Sigma\nabla_x^2V)\}`$. LQR's
  Riccati equation is its linear-quadratic case.
- Value iteration converges because the Bellman operator is a γ-contraction
  ([05](05-value-methods.md)).

## Exam angle

- Planning with a known or identified model vs model-free RL.
- Why replan (MPC); why shooting fails over long horizons; LQR's closed form and its stochastic
  and nonlinear extensions.

## Project

- Merton's fraction is the HJB solution. For log utility $`V(t,w)=\log w+g^*(T-t)`$, and the max
  over π is pointwise, $`\max_\pi\{\pi(\mu-r)-\frac12\pi^2\sigma^2\}`$, so
  $`\pi^*=(\mu-r)/\sigma^2`$.
- Proportional costs turn it into a free-boundary (singular control) problem: inside the no-trade
  region the HJB holds, and outside it you trade to the nearest edge (Davis & Norman 1990).
  Small-cost asymptotics give the cube-root width ([proposal](../proposal.md)).
- The model is known, so backward induction on a grid of (pre-trade fraction, time), with
  quadrature over returns, gives the band of our discrete, finite-horizon problem: a benchmark
  closer to the environment than the continuous-time formula.
- Expect "why RL if the model is known?" in the oral: see
  [project-map](project-map.md#oral-defense).
