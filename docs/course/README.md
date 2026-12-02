# Course context: I404 Reinforcement Learning (UdeSA, spring 2026)

Compressed notes of everything the course covered: topics, order, what the professors stressed
and graded, and how it maps to this project. Start here and open only the files a task needs.

- **Source:** the campus export `I404 - 123195_2026122_1720.zip` (theory slides, practical and
  tutorial decks, exercise guides, a past midterm, the TPs with our submissions and feedback). It
  isn't versioned; these notes stand in for it.
- **Staff:** Claudio Pose (theory), Gabriel Torre and Nicolás Romero (tutorials and practicals),
  Tomás Chimenti.
- **Lineage:** the theory slides adapt Sergey Levine's Berkeley CS 285, used with permission. CS
  285's lectures and notation are the reference when a slide is unclear.
- **Books:** required, Sutton & Barto, _Reinforcement Learning: An Introduction_, and Graesser &
  Keng, _Foundations of Deep Reinforcement Learning_; optional, Morales, _Grokking Deep RL_, and
  Bertsekas, _Reinforcement Learning and Optimal Control_.

## How to navigate

- A modeling or experiment decision for the project: [project-map.md](project-map.md) first; it
  points to the topic files behind each decision.
- Report, diagnostic case, or oral defense: the "Exam angle" section of each topic file, and
  [assessments.md](assessments.md) for what the professors graded and said.
- Writing the report in Spanish: [glossary.md](glossary.md) has the course's terms.
- The slides are terse and contain errors. The professor corrected some in class and we don't
  have those corrections. Each file's "Slide caveats" lists the errors we checked against the
  references; when a slide disagrees with CS 285, Sutton & Barto, or the original paper, the
  reference wins.
- Tags: Tn = theory class n, Pn = practical class n, TP = graded assignment, "p12" = slide page.
  "[reading]" marks content from an assigned reading rather than the slides; "[inferred]" marks
  our inference.

## Timeline

Order from the official calendar, which pairs each practical with two theory classes. The
material has no class dates; the dated anchors below come from campus timestamps.

First half, evaluated in the written midterm:

- T1 Introduction and course overview; T2 Supervised learning of behaviors. P1: MDPs, policy
  parametrization, Markov property; ALVINN and trail-following drone readings. →
  [01](01-foundations.md), [02](02-imitation.md)
- T3 Introduction to RL; T4 Policy gradients 1. P2: TP1 kickoff, imitation notebook; REINFORCE
  and ARS readings. TP1 runs T3-T10. → [01](01-foundations.md), [03](03-policy-gradient.md)
- T5-T6 Actor-critic 1-2. P3: PyTorch tutorial; A3C and DDPG readings. →
  [04](04-actor-critic.md), [07](07-advanced-ac.md)
- T7-T8 Value-based methods 1-2. P4: "Debugging RL"; DQN and Double DQN readings. →
  [05](05-value-methods.md)
- T9 Value-based methods 3; T10 Policy gradients 2. P5: Rainbow and PPO readings. →
  [05](05-value-methods.md), [06](06-advanced-pg.md)
- T11 Actor-critic 3; T12 Exploration 1. P6: TP2 kickoff; TD3 and SAC readings. TP2 runs
  T11-T18. → [07](07-advanced-ac.md), [08](08-exploration.md)
- T13 Exploration 2; T14 buffer slot. P7: bandits notebook; gSDE ("SDE 2020") reading. →
  [08](08-exploration.md)
- T15 mock exam; T16 and P8 review; midterm.

Second half, evaluated in the final project's oral exam:

- T17 Optimal control and planning 1; T18 Model-based methods 1. P9: convergence of value
  iteration; Dreamer 1-3 reading. → [09](09-optimal-control.md), [10](10-model-based.md)
- T19 Model-based methods 2; T20 Model-based methods 3 and planning 2. P10: final project
  kickoff; TD-MPC 1-2, AlphaZero, and MuZero readings. The project runs T19 to the end. →
  [10](10-model-based.md)
- T21 Offline RL; T22 Inference and control. P11: RLVS 2021 "tips and tricks"; IQL reading. →
  [11](11-offline-rl.md), [12](12-control-as-inference.md)
- T23 Inverse RL and RLHF; T24 RL with sequence models. P12: DeepSeek and Decision Transformer
  readings. → [13](13-inverse-rl-rlhf.md), [14](14-sequence-models.md)
- T25 Transfer and meta-learning; T26 Open problems. P13: poster sharing. →
  [15](15-transfer-meta.md), [16](16-open-problems.md)
- T27-T28 free; T29 and P15 review; T30 "Parcial 2" slot; project poster session. The program
  has a single midterm and evaluates T17-T26 in the project oral, so that slot is the project
  evaluation [inferred].

Practical decks in the zip: P1 (MDPs, imitation), and three math-heavy decks that replace the
calendar's P3-P5: REINFORCE without baseline; REINFORCE with baseline, A2C, and GAE; Bellman,
value iteration, policy iteration, and Q-learning. Tutorials 5 (DDPG and A3C papers, exercises)
and 6 (DQN, Rainbow) come from the problem sessions.

Dated anchors: P1 deck Aug 7; P3 and P4 decks Aug 27; P5 deck Sep 17; TP1 submitted Sep 21;
TP2 assignment's last version Oct 14; final project assignment Nov 8; TP2 submitted Nov 10;
project due Nov 29; oral defense around Dec 10.

## Files

- [01-foundations](01-foundations.md): RL elements, MDP and POMDP, Markov property, objective,
  Q, V, and A, algorithm families, on- and off-policy.
- [02-imitation](02-imitation.md): behavioral cloning, distribution shift (εT²), DAgger,
  multimodal and non-Markov experts.
- [03-policy-gradient](03-policy-gradient.md): REINFORCE, score functions, reward-to-go,
  baselines, discount, importance sampling, natural gradient.
- [04-actor-critic](04-actor-critic.md): critics, bootstrap vs Monte Carlo, batch and online AC,
  A2C and A3C, off-policy AC, n-step returns, GAE.
- [05-value-methods](05-value-methods.md): Bellman operators and contraction, value and policy
  iteration, Q-learning, fitted Q, DQN, Double DQN, Rainbow, R2D2, NGU, Agent57.
- [06-advanced-pg](06-advanced-pg.md): performance difference, KL trust region, natural
  gradient, TRPO, PPO.
- [07-advanced-ac](07-advanced-ac.md): DDPG, TD3, SAC.
- [08-exploration](08-exploration.md): bandits, regret, UCB, counts and pseudo-counts, Thompson
  sampling, information gain, reward-free exploration, gSDE.
- [09-optimal-control](09-optimal-control.md): planning, shooting, CEM, MCTS and UCT,
  collocation, LQR and iLQR, MPC, HJB.
- [10-model-based](10-model-based.md): learned dynamics, distribution shift, MPC, aleatoric and
  epistemic uncertainty, ensembles, latent models, Dyna, Dreamer, MuZero.
- [11-offline-rl](11-offline-rl.md): distribution shift on actions, importance sampling, doubly
  robust estimation, policy constraints, AWAC, IQL, CQL.
- [12-control-as-inference](12-control-as-inference.md): optimality variables, soft Bellman,
  max-entropy RL, soft Q-learning.
- [13-inverse-rl-rlhf](13-inverse-rl-rlhf.md): feature matching, MaxEnt IRL, guided cost
  learning, the GAN view, preference reward models.
- [14-sequence-models](14-sequence-models.md): partial observability, history as state, recurrent
  replay, language models as RL, Decision Transformer.
- [15-transfer-meta](15-transfer-meta.md): zero- and few-shot transfer, domain adaptation,
  sim-to-real, domain randomization, contextual policies, meta-RL.
- [16-open-problems](16-open-problems.md): convergence, sample efficiency, generalization, MARL.
- [assessments](assessments.md): grading, TP1 and TP2 with our results and the feedback, the
  midterm, the final project.
- [project-map](project-map.md): course concepts behind each project decision, validation
  checklist, oral defense prep.
- [glossary](glossary.md): the course's Spanish terms, and notation.
