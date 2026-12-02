# 04 Actor-critic: critics, bootstrapping, n-step returns, GAE

T5-T6, second half of P4, tutorial 5, readings A3C and DDPG · Refs: CS 285 L6, Graesser ch. 6 ·
Prev [03](03-policy-gradient.md) · Next [05](05-value-methods.md) · [index](README.md)

## Core

- Idea: replace the single-sample reward-to-go with an estimate of $`Q^\pi(s_t,a_t)`$ and subtract
  $`V^\pi(s_t)`$:
  $`\nabla J\approx\frac1N\sum_{i,t}\nabla\log\pi_\theta(a_{i,t}|s_{i,t})\hat A^\pi(s_{i,t},a_{i,t})`$.
- Fit only V: $`Q^\pi(s_t,a_t)\approx r(s_t,a_t)+\gamma V^\pi(s_{t+1})`$, so
  $`A^\pi\approx r+\gamma V^\pi(s')-V^\pi(s)`$. V has fewer inputs than Q and needs fewer samples.
- Policy evaluation is supervised regression of $`\hat V_\phi(s)`$ on targets: Monte Carlo
  $`y_t=\sum_{t'\ge t}\gamma^{t'-t}r_{t'}`$ (unbiased, high variance; one rollout per state, but
  the network generalizes across similar states) or bootstrapped
  $`y_t=r_t+\gamma\hat V_\phi(s_{t+1})`$ (low variance, biased while $`\hat V_\phi`$ is wrong).
- Batch AC: sample with π; fit $`\hat V_\phi`$; $`\hat A=r+\gamma\hat V(s')-\hat V(s)`$; gradient
  step. Online AC does the same per transition. The discount keeps infinite sums finite. The
  slides call $`\gamma^{t'-t}`$ inside the reward-to-go "better to use" and an extra $`\gamma^{t-1}`$
  on the score "more logical": it is the exact gradient of the discounted objective, but it
  down-weights late decisions.
- Architecture: two networks (simple, stable) or one trunk with policy and value heads (shared
  features, interfering gradients).
- Parallel workers fill the batch: synchronous (A2C) or asynchronous (A3C), where some samples
  come from slightly stale policies; the bias is small and it works well.
- Off-policy AC with a replay buffer: V is wrong for old data, so learn $`Q_\phi(s,a)`$ with
  target $`y=r+\gamma\hat Q_\phi(s',a')`$, $`a'\sim\pi_\theta(\cdot|s')`$ from the current policy,
  and compute the actor gradient with fresh actions $`a^\pi\sim\pi_\theta(\cdot|s)`$ and Q in
  place of A (more variance, but sampling actions is free). States still come from old policies;
  that is accepted. This is the template for DDPG and SAC ([07](07-advanced-ac.md)).
- Bias and variance: AC's gradient has low variance but is biased by critic errors; PG's is
  unbiased with high variance. A state-dependent baseline in PG keeps it unbiased and lowers the
  variance. An action-dependent control variate needs a correction term (Q-Prop style).
- n-step: $`\hat A_n=\sum_{t'=t}^{t+n-1}\gamma^{t'-t}r_{t'}+\gamma^n\hat V(s_{t+n})-\hat V(s_t)`$.
  Critic bias matters less when discounted from further away, and variance grows with distance,
  so cut at n: larger n, more variance and less bias. Pick n by trial and error, or mix several.
- GAE: $`\hat A^{GAE}_t=\sum_l(\gamma\lambda)^l\delta_{t+l}`$ with
  $`\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)`$. The k-step advantage telescopes to
  $`\sum_{l<k}\gamma^l\delta_{t+l}`$, and GAE is their exponential average with weights
  $`(1-\lambda)\lambda^{k-1}`$. λ = 0: the TD residual (most bias, least variance); λ = 1: Monte
  Carlo minus the baseline (unbiased for any V, most variance). Computed backward:
  $`\hat A_t=\delta_t+\gamma\lambda\hat A_{t+1}`$.
- P4, after Sutton & Barto: REINFORCE with a learned baseline isn't actor-critic. It becomes AC
  when the critic bootstraps, and only then can critic errors bias the gradient.

## Exam angle

- Bootstrapped vs Monte Carlo value targets: variance vs bias, and learning from incomplete
  episodes.
- Asynchronous parallel AC: workers act with stale policies, so the data is slightly off-policy.
  Q(s, a) stays valid for any action taken, while V and A belong to the policy that generated the
  data; that's why Q is preferred there.
- n-step returns: as n grows, bias falls and variance rises. GAE: λ interpolates between them.

## Slide caveats

- T5-T6 p30 sums the n-step rewards up to t+n; with $`\gamma^nV(s_{t+n})`$ the sum stops at t+n-1.
- T5-T6 p7 writes $`Q\approx r+V(s')`$ without γ (undiscounted at that point; later slides add it).

## Project

- With log-return rewards the frictionless value is known: under π\* the expected sum of future
  rewards from time t is $`g^*(T-t)`$, time in years, with
  $`g^*=r+\frac12\left(\frac{\mu-r}{\sigma}\right)^2`$ (continuous time; discrete steps differ at
  O(Δt)). The critic can be checked against it, as TP2 did with its probe environments. If
  time-to-go isn't observed, V(s) can't represent it and bootstrapped advantages are biased
  ([14](14-sequence-models.md)).
- With a finite horizon and γ = 1, λ is the main variance knob.
