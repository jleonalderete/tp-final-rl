# 16 Open problems, sample efficiency, multi-agent RL

T26 · Refs: CS 285 L23 · Prev [15](15-transfer-meta.md) · [index](README.md)

## Core

- Map of the course: model-free (PG: REINFORCE, TRPO, PPO; actor-critic: SAC; value: DDQN), with
  exploration across all of them; control and model-based (LQR, MPC; model-based with MPC or with
  a policy); imitation learning; inverse RL between imitation and control.
- Problems shared by every algorithm: convergence isn't guaranteed and the right settings are
  hard to find; sample efficiency and training time grow with the problem's dimension;
  generalization to unseen scenarios; specifying the reward.
- Convergence: non-tabular Q-learning loses the contraction, and has many hyperparameters
  (buffer size, Polyak coefficient or target period, learning rate, distance between policies).
  PG is simple but has the highest variance; baselines only help so much, it needs very many
  samples, and its few hyperparameters are still hard to tune. Model-based methods need many
  samples for a good model, and the derived policy exploits its errors.
- Sample efficiency, from most to fewest samples: gradient-free (~100M, weeks), on-policy online
  methods and PG, value-based with replay (~100K, days), deep model-based, shallow model-based
  (~1K, minutes). Fewer samples cost more implementation and compute; choose by what a sample
  costs.
- Generalization: a human keeps correcting the reward or limiting the policy; behavior may not be
  quite what we want, so the reward gets reformulated; unseen situations are hard even for
  people, and multi-task makes it worse.
- Conceptual open problems: specifying the reward; fully autonomous learning in real, unbounded
  environments (resets); robustness to changes in dynamics and unknown scenarios; choosing
  between exploring and exploiting; transferring knowledge.
- Real world: setups that take the human out of the loop, and learned resets (the course's
  pendulum).
- MARL: a Markov game $`\langle S,\{A_i\},P,\{r_i\},\gamma\rangle`$ with a joint action. Each agent
  sees a non-stationary environment because the others are learning. Cooperative (shared reward;
  credit assignment, coordination, stability): independent learners (independent Q-learning,
  mean-field) or centralized training with decentralized execution (VDN, QMIX, MADDPG, MAPPO).
  Competitive (zero-sum or general): approximate a Nash equilibrium with best-response training
  against the opponents' average policy, or NFSP (RL best response plus a supervised average
  strategy). Mixed settings combine both.

## Exam angle

- Choose a family for a given problem from sample cost, stability, and action space.

## Project

- Simulated samples are cheap, so on-policy methods are affordable; the binding constraints are
  gradient noise and diagnosing convergence
  ([project-map](project-map.md#validation-aligned-with-the-course)).
