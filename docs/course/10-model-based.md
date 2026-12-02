# 10 Model-based RL

T18-T20, readings Dreamer 1-3, TD-MPC 1-2, AlphaZero, MuZero · Refs: CS 285 L11 and L12 · Prev
[09](09-optimal-control.md) · Next [11](11-offline-rl.md) · [index](README.md)

## Core

- Why: a good model predicts the system and makes long-horizon planning simple. An inaccurate one
  can be useless, depending on its uncertainty, and we often see observations, not states.
- Version 0.5: run a random (careful) policy, fit $`f(s,a)\to s'`$, deterministic or stochastic,
  by supervised learning, and plan with T17's methods. Fine for physical models with few
  parameters; fails for expressive ones because planning visits states the data never covered:
  distribution shift, as in BC.
- Version 1.0: plan, execute, add the new transitions, refit. Like DAgger, but labels are free.
- Version 1.5: MPC: plan N steps, execute only the first, replan. Avoids driving a long open-loop
  plan into unrecoverable states.
- Simple models help early, with little data; deep models win later. Use both.
- Uncertainty: plan cautiously where the model is unsure, and move into unknown regions
  gradually. Aleatoric uncertainty is noise, irreducible; epistemic is lack of knowledge,
  reducible with data. Output entropy only captures aleatoric uncertainty: an overfit network is
  confident on its training data.
- Estimating epistemic uncertainty: Bayesian networks (a distribution over weights, like an
  infinite ensemble) or bootstrap ensembles of a few tens of networks (resampling with
  replacement; random initialization alone often suffices). Plan by sampling
  $`\theta\sim p(\theta|D)`$ per rollout and averaging the reward over models.
- Latent models for images: learn $`p(o|s)`$, $`p(s'|s,a)`$, and $`p(r|s,a)`$ by maximum
  likelihood with an encoder, either per step $`q_\psi(s_t|o_t)`$ (easy, imprecise) or a full
  smoother $`q_\psi(s_t,s_{t+1}|o_{1:T},a_{1:T})`$ (precise, harder).
- Learning a policy by backpropagating through the model over many steps is ill-conditioned:
  gradients explode or vanish depending on the time step, as in shooting. Use the model as a
  simulator for a model-free learner instead.
- Long model rollouts compound error (εT² again). Short rollouts branched from real visited
  states fix that, but their data doesn't come from the current policy: use an off-policy
  learner (Q-learning, SAC), not PG.
- Dyna (Sutton 1991): Q-learning with real updates plus K updates on model-simulated transitions.
  Dyna-style (MBPO-like): collect real data, fit the model, run N short model rollouts into a
  buffer, update model-free off-policy.
- Summary: sample efficient; model errors become policy errors because the optimizer exploits
  them; short rollouts can still leave the data distribution.
- Readings [reading]: Dreamer 1-3 learns a recurrent latent world model and trains an
  actor-critic in imagination; TD-MPC 1-2 plans in a learned latent space with a learned value as
  the terminal cost; AlphaZero runs MCTS on known rules guided by policy and value networks;
  MuZero runs MCTS on a learned model that predicts reward, value, and policy.

## Exam angle

- Why naive model learning fails (distribution shift) and the DAgger-like and MPC fixes.
- Aleatoric vs epistemic uncertainty; ensembles; planning under model uncertainty.
- Why short Dyna-style rollouts, and why off-policy learners for them.

## Project

- Our dynamics are known and simulated, so there is nothing to learn; the model-based angle is
  planning, the DP benchmark in [09](09-optimal-control.md).
- With real data, "learning the model" means estimating μ and σ, and epistemic uncertainty
  dominates: the standard error of μ̂ is σ/√T, with T in years ([proposal](../proposal.md)).
