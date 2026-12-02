# 03 Policy gradient: REINFORCE, variance reduction, off-policy and natural gradients

T4, P3, first half of P4, TP1, demo notes on baselines · Refs: CS 285 L5, Sutton & Barto ch. 13,
Graesser ch. 2, Spinning Up part 3 · Prev [02](02-imitation.md) · Next
[04](04-actor-critic.md) · [index](README.md)

## Core

- Log-derivative trick: $`\nabla_\theta p_\theta=p_\theta\nabla_\theta\log p_\theta`$, so
  $`\nabla J=E_\tau[\nabla\log p_\theta(\tau)\,r(\tau)]`$. The initial state and the dynamics in
  $`\log p_\theta(\tau)`$ don't depend on θ and drop out:
  $`\nabla J=E[(\sum_t\nabla\log\pi_\theta(a_t|s_t))(\sum_tr(s_t,a_t))]`$. Unbiased and model-free,
  and r is only evaluated, never differentiated. Valid with observations instead of states.
- REINFORCE: sample N trajectories with $`\pi_\theta`$, average the estimator, take
  $`\theta\leftarrow\theta+\alpha\nabla J`$. It raises the probability of high-return trajectories:
  formalized trial and error. On-policy: samples are discarded after each update.
- Score functions (P3). Gaussian with fixed σ:
  $`\nabla\log\pi=\frac{a-\mu_\theta(s)}{\sigma^2}\nabla\mu_\theta(s)`$, so the mean moves toward
  sampled actions with positive return and away from those with negative return; the score's
  scale grows as 1/σ. Softmax over logits f: $`\nabla f(s,a)-E_{a'\sim\pi}[\nabla f(s,a')]`$,
  observed minus expected.
- Problems (T4): high variance, and sensitivity to the reward's offset, because it weighs absolute
  returns (with all-positive rewards every sampled action gets pushed up).
- Reward-to-go (causality): weight each score by $`\hat Q_{i,t}=\sum_{t'\ge t}r_{t'}`$. Still
  unbiased, because the score has zero mean, $`E_{a\sim\pi}[\nabla\log\pi(a|s)]=\nabla\sum_a\pi=0`$,
  and past rewards are fixed before $`a_t`$ is sampled.
- Baselines: subtract any b that doesn't depend on $`a_t`$; unbiased by the same lemma. Choices: the
  batch's mean return; the optimal constant $`b^*=E[g^2r]/E[g^2]`$ per parameter, with g the score;
  a time-dependent mean; the state-dependent $`V^\pi(s_t)`$, which gives the advantage. A baseline
  that depends on $`a_t`$ biases the gradient. $`b^*(s)\approx V^\pi(s)`$ when score magnitudes are
  similar across actions (demo notes). A poorly fit baseline costs variance reduction, never bias.
- Discount (P4): $`G_t=\sum_k\gamma^{k-t}r_k`$. γ sets how far credit reaches, about $`1/(1-\gamma)`$
  steps (0.9 → 10, 0.99 → 100, 0.999 → 1000, with about 63-65% of the weight inside that window).
  Too short: bias; too long: variance. With γ < 1 the estimator targets a truncated objective.
- Off-policy PG (T4): importance weights $`\prod_t\pi_{\theta'}(a_t|s_t)/\pi_\theta(a_t|s_t)`$ (the
  dynamics cancel) let old samples be reused, but the product is exponential in T and the
  variance explodes. Dropping the state-marginal ratio gives the first-order surrogate behind TRPO
  and PPO ([06](06-advanced-pg.md)).
- Natural (covariant) gradient (T4): with $`r=-s^2-a^2`$ and $`\pi=\mathcal N(ks,\sigma^2)`$,
  θ = (k, σ), the parameters have very different sensitivities and the vanilla gradient field is
  ill-conditioned. Constrain the step in policy space instead of parameter space:
  $`D_{KL}\approx\frac12\Delta\theta^TF\Delta\theta`$ with the Fisher matrix
  $`F=E[\nabla\log\pi\,\nabla\log\pi^T]`$, and $`\theta\leftarrow\theta+\alpha F^{-1}\nabla J`$.
- Practice (P3, TP1): sample actions while training (argmax makes the policy deterministic too
  early); normalize returns within the batch, which already acts as a constant baseline; Adam;
  minimize $`-\log\pi\cdot\hat A`$.

## Exam angle

- Why ∇J doesn't depend on the transition probabilities: they don't depend on θ and vanish from
  the log.
- REINFORCE for Balancio (the lab's self-balancing robot), real robot or approximate simulator?
  On-policy PG needs many fresh trajectories: the simulator gives volume but its bias carries
  into the policy; the real robot gives the true gradient at a high time cost. Importance
  sampling reuses old samples on either, while the policy stays close.
- Constant vs state-dependent baseline: both unbiased; V(s) removes each state's level and
  reduces variance more, but must be learned (Monte Carlo averages need repeated visits to a
  state; a network generalizes across similar states).
- Reward-to-go vs the full return; reusing old samples; Euclidean vs KL steps.
- One-step softmax exercise: R(A) = 2, R(B) = 0, θ = 0:
  $`\nabla J=2\pi_A(1-\pi_A)(1,-1)=(0.5,-0.5)`$, and α = 0.1 gives θ' = (0.05, -0.05), toward A.
- Midterm Q1: derive ∇J, its N-trajectory estimate, then justify each step to the advantage form
  (causality, baseline, $`E[G_t|s_t,a_t]=Q^\pi`$).

## Slide caveats

- T4 p25 drops the ½ in $`D_{KL}\approx\frac12\Delta\theta^TF\Delta\theta`$; T10 has it.
- T4 p26: TRPO bounds the KL divergence between policies, not a difference between parameters.
- Midterm 2C 2025 Q1 says "objective of supervised learning"; it means the RL objective.

## Project

- Gaussian policy over the risky fraction: the score above is what moves the mean toward π\*.
- The frictionless per-step objective is a concave quadratic in the action,
  $`E[\log\text{-return}]\approx(r+\pi(\mu-r)-\frac12\sigma^2\pi^2)\Delta t`$: the same shape as T4's
  ill-conditioning example, so the natural-gradient argument applies directly.
- The signal is tiny against per-step noise ([proposal](../proposal.md)); reward-to-go,
  baselines, and large batches are the levers this class teaches.
