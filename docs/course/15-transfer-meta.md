# 15 Transfer and meta-learning

T25 · Refs: CS 285 L22 · Prev [14](14-sequence-models.md) · Next [16](16-open-problems.md) ·
[index](README.md)

## Core

- Transfer knowledge (the policy, a latent representation, value functions, the model) from a
  source domain to a target domain, such as the same task with a slightly different robot.
- Shots: zero-shot (deploy as is), one-shot (one target trial to adjust), few- and many-shot.
- Kinds: forward transfer (train so the policy can be adapted to a slightly different
  environment or actor), multi-task transfer (train on many tasks, transfer within their
  distribution), meta-learning (learn how to learn new tasks quickly).
- Difficulties: observations measured differently or meaning something else; different dynamics;
  hard limits (actions impossible in the target); finetuning needs exploration, but source
  policies end up nearly deterministic; adaptation can be slow.
- Domain adaptation: if only the observation representation differs, learn a mapping between the
  domains, which takes some target samples. If the dynamics differ or some actions are
  impossible (typical sim-to-real), use target samples to judge which transitions are feasible,
  and lower the training reward of the infeasible ones.
- Sim-to-real (forward): simulation is cheap, so vary the dynamics parameters and add noise to
  train policies robust enough for zero-shot deployment (domain randomization).
- Multi-task: draw a task per episode; a contextual policy $`\pi_\theta(a|s,\omega)`$ is told the
  task, and it's goal-conditioned when ω is a goal.
- Meta-learning: the supervised version learns $`f_{learn}`$ from many datasets. Meta-RL,
  $`\theta^*=\arg\max_\theta\sum_iE_{\pi_{\phi_i}}[R(\tau)]`$ with $`\phi_i=f_\theta(\mathcal M_i)`$,
  is usually an RNN conditioned on the history $`(s,a,r)_{1:t}`$, which also learns how to explore.
  As a POMDP: infer a task variable $`z\sim\hat p(z|s_{1:t},a_{1:t},r_{1:t})`$ and act with
  $`\pi_\theta(a|s,z)`$.
- Course hardware: the inverted pendulum (github.com/Gabo-Tor/pendulum), a suggested sim-to-real
  final topic with domain randomization.

## Exam angle

- Zero-shot vs few-shot; why domain randomization; contextual and goal-conditioned policies;
  meta-RL as inference of a hidden task.

## Project

- An agent with fixed (μ, σ, cost) learns one constant and one band: nothing to transfer.
  Conditioning the policy on (μ, σ, cost) and randomizing them in training is multi-task transfer
  with a contextual policy, and evaluating it on historical returns is zero-shot sim-to-real
  ([proposal](../proposal.md), stage B).
