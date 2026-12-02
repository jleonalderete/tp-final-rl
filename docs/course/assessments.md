# Assessments: rules, TPs, midterm, final project

What was graded, how, and what the professors said about our work. · [index](README.md) ·
[project-map](project-map.md) · [assignment](../assignment.md)

## Grading and rules (program)

- Final grade = 0.15·TP1 + 0.2·TP2 + 0.3·P1 + 0.35·PF, with P1 the midterm and PF the final
  project.
- To pass: every TP and the PF, plus the midterm or its make-up (whose grade replaces the failed
  one).
- TPs are group work graded 0-10. Late: capped at 8. Failed: resubmit, capped at 6, always with
  an oral. The staff may take an oral on any TP.
- PF: group work, graded in an oral during finals week together with the second-half contents
  (T17-T26). Each member answers.
- The sources disagree on counts: the program says "three TPs" in one place and two elsewhere,
  T1 says "pass both midterms", and the calendar has a "Parcial 2" slot. The program's grading
  formula (two TPs, one midterm, the PF) is what applies.

## TP1: policy gradient (REINFORCE)

- Implement REINFORCE (Sutton & Barto 13.3) with PyTorch and Gymnasium ≥ 1.0. Report of at most
  3 pages plus a zip with the code.
- Probe environments first, each a `gymnasium.Env`, γ = 0.99: TwoAZeroObsOneStep (one step,
  constant observation, ±1 by action), TwoARandomObsOneStep (the good action depends on the
  observation), LineWorldEasyEnv (6 cells, +1 at the right end), LineWorldMirrorEnv (4 cells,
  actions inverted in the second, -1 per step). Then CartPole-v1 and Acrobot-v1.
- Required: a 20-20 ELU policy network (free to vary); sampled actions (Categorical), not argmax;
  Adam; returns normalized within the batch; per environment, return per episode with reference
  lines for a random agent and for constant-action agents; policy loss per episode ("RL loss
  curves don't have the canonical ML shape"); videos of the deterministic final policy.
- Part 4 (not needed to pass): REINFORCE with a learned V(s) baseline (one 20-unit ELU layer),
  fit by MSE to the returns, compared against no baseline.
- Report questions: what each probe environment debugs, the slowest environment and why, the
  most time-consuming part of the work.
- Our submission: each probe environment isolates one failure (the loss's sign; aligning
  observations with stored log-probs; discounting; sampling vs argmax). Normalizing returns per
  batch already acts as a constant baseline, so V(s) added stability more than speed on CartPole,
  and nothing on Acrobot.
- **Feedback:** "Very good work; you're one of the few who plots and interprets the value
  network's loss. On CartPole the value network seems not to have converged, because its loss
  never stabilizes."

## TP2: Q-learning and DQN

- Q-learning on FrozenLake-v1, 4x4, slippery: ε-greedy with
  ε = ε_min + (ε_max - ε_min)·exp(-decay·episode); frozen-table evaluation with ε = 0 and 0.1;
  the greedy policy drawn as arrows; a video.
- DQN (replay buffer, target network, 64-64 ReLU) validated on four probe environments with known
  Q: ConstantRewardEnv (Q = 1), RandomObsBinaryRewardEnv (Q = ±observation),
  TwoStepDelayedRewardEnv (Q(0) = γ, Q(1) = 1), TwoActionRewardEnv (Q = +1 and -1). Each failure
  points to one bug: loss or optimizer; gradient flow; discounting; argmax or indexing of the
  taken action.
- CartPole-v1 with reference hyperparameters (500 episodes, buffer 10k, batch 64, γ = 0.99,
  lr 1e-3, ε from 1 to 0.05, target update every 500 steps); a MountainCar-v0 competition with a
  chronological experiment log, failures included; DQN vs REINFORCE on CartPole in episodes and
  in wall time on the same machine.
- Report of at most 5 pages. Every learning curve: at least 3 seeds, a mean line, and a shaded
  spread.
- Our submission: a 128k-run hyperparameter search on FrozenLake scored with the exact success
  probability (Bellman on the known transition table) instead of noisy 100-episode estimates;
  potential-based shaping with the mechanical energy made MountainCar learnable; DQN on CartPole
  never stabilized (final training return 281 ± 124 across seeds), so we kept the best
  checkpoint.
- **Feedback:** "Excellent work; a very rigorous hyperparameter search on FrozenLake, and the
  MountainCar log in a table is impeccable. A pity CartPole didn't converge: it would have been
  good to train longer or tune hyperparameters until the curve reaches 500 and stays near it."

## Midterm (first half, written)

The 2C 2025 exam, 10 points: derive ∇J for the RL objective, its sample estimate, and the
advantage form (2); a huge random-policy buffer with no further sampling, PG or Q-learning? (1);
Balancio (continuous angle, rate, and velocity command): DQN, Double DQN, DDPG? (1); the terms
γ, R, α, H in SAC's objective (1); Bellman equations and the linear solve for a two-state chain
(2); questions on DQN pseudocode (3). The exercise guide has the same flavor: basic concepts,
PG, AC, value methods, exploration, integrative problems. Answers are in each topic file's "Exam
angle".

## Final project

Rules, report structure, and diagnostic case: [../assignment.md](../assignment.md). Beyond it:

- The calendar first planned a "TP Final PPO"; the published assignment offers topics instead,
  ours among them.
- Grading weighs the reasoning and the discriminating experiment, not scope. In the oral any
  member can be asked about any part, and about T17-T26.
- What the TP feedback shows they look for: curves that reach the optimum and stay there, critic
  losses plotted and interpreted, several seeds with their spread, reference lines, and a
  chronological log with the failures. See
  [project-map](project-map.md#validation-aligned-with-the-course).
