# 05 Value-based methods: dynamic programming, Q-learning, DQN and its extensions

T7-T9, P5, tutorial 6, TP2, readings "Debugging RL", DQN, Double DQN, Rainbow · Refs: CS 285 L7
and L8, Sutton & Barto ch. 4 and 6, Graesser ch. 4 and 5 · Prev [04](04-actor-critic.md) · Next
[06](06-advanced-pg.md) · [index](README.md)

## Core: tabular, known model

- Policy iteration: evaluate $`A^\pi`$, set $`\pi'(s)=\arg\max_aA^\pi(s,a)`$ (greedy,
  deterministic), repeat. Value iteration skips the explicit policy:
  $`V(s)\leftarrow\max_a[r(s,a)+\gamma E[V(s')]]`$, or the same on Q.
- Bellman equations (P5):
  $`V^\pi(s)=\sum_a\pi(a|s)\sum_{s',r}p(s',r|s,a)[r+\gamma V^\pi(s')]`$ and
  $`Q^\pi(s,a)=\sum_{s',r}p(s',r|s,a)[r+\gamma\sum_{a'}\pi(a'|s')Q^\pi(s',a')]`$; the optimality
  versions replace the average over actions with a max. A finite discounted MDP has a
  deterministic stationary optimal policy.
- All four Bellman operators are γ-contractions in the sup norm: the max doesn't amplify
  differences, averages don't either, and γ shrinks them. Banach gives a unique fixed point and
  convergence, $`\|V_k-V^*\|_\infty\le\gamma^k\|V_0-V^*\|_\infty`$. Stopping rule:
  $`\|V-V^*\|_\infty\le\rho(V)/(1-\gamma)`$ with ρ the Bellman residual, so stop when
  $`\Delta\le(1-\gamma)\varepsilon`$.
- Policy improvement: greedy with respect to $`V^\pi`$ gives $`V^{\pi'}\ge V^\pi`$ in every state
  (the operator is monotone); if the greedy policy is π itself, π is optimal.
- Worked example (P5, midterm Q5): $`V(s_1)=0.7[5+0.9V(s_2)]+0.3[0]`$ and
  $`V(s_2)=0.6[2+0.9V(s_1)]+0.4[10]`$ give $`V(s_1)\approx10.27`$ and $`V(s_2)\approx10.75`$.

## Core: function approximation

- Tables explode with dimension, so use a network. Fitted value iteration needs the model (the
  expectation over s') and several actions per state.
- Fitted Q iteration: targets $`y=r+\gamma\max_{a'}Q_\phi(s',a')`$ from (s, a, r, s') transitions;
  any behavior data works (off-policy); a single network.
- Online Q-learning: one transition at a time, a step along the TD error $`y-Q(s,a)`$. Needs
  exploration: ε-greedy with decaying ε, or Boltzmann $`\pi(a|s)\propto\exp Q(s,a)`$, which explores
  among similar actions and skips known-bad ones.
- Tabular convergence (P5): every (s, a) updated infinitely often, and steps with
  $`\sum\alpha=\infty`$, $`\sum\alpha^2<\infty`$. Off-policy because the target uses the greedy max,
  not the behavior action. SARSA uses the behavior action: on-policy, and the safer path in cliff
  walking.
- No guarantee with networks: the fitted backup is the Bellman operator (a sup-norm contraction)
  followed by a projection onto representable functions (an L2 contraction), and their
  composition isn't a contraction. The same holds for fitted V in actor-critic. Q-learning isn't
  gradient descent either: no gradient flows through the target.
- Deep Q-learning fixes: a replay buffer breaks the correlation between consecutive samples and
  gives large, low-variance batches, and it must keep receiving new data; a target network
  $`Q_{\phi'}`$, copied every N steps or tracked by Polyak averaging
  $`\phi'\leftarrow\tau\phi+(1-\tau)\phi'`$, fixes the regression target. DQN: buffer of about 1e6,
  one gradient step per environment step, slow target updates. Online Q-learning, DQN, and fitted
  Q iteration are the same three processes (collect, update target, regress) at different rates.
- Overestimation: $`E[\max_aQ]\ge\max_aE[Q]`$, and the noise is correlated across backups. Double Q
  selects with the current network and evaluates with the target network:
  $`y=r+\gamma Q_{\phi'}(s',\arg\max_{a'}Q_\phi(s',a'))`$.
- n-step targets: faster early learning while Q is poor, but only correct on-policy; keep n
  small, use importance weights, or accept the error.
- Continuous actions make the max hard: sample actions and keep the best, CEM or CMA-ES, a Q
  that is easy to maximize (NAF, quadratic in a; less expressive), or a network that outputs the
  argmax (DDPG, [07](07-advanced-ac.md)).
- Rainbow (Hessel et al. 2018) combines Double DQN, prioritized replay (sample by |TD error|,
  Schaul et al.), dueling heads Q = V + A (Wang et al.), multi-step targets, distributional RL
  (learn the return distribution, Bellemare et al.), and noisy nets (learned weight noise for
  exploration). R2D2: dueling network with an LSTM, replay of 80-step sequences, 256 parallel
  actors, n-step targets. NGU: R2D2 plus an intrinsic novelty reward, both approximated with a
  UVFA. Agent57: separate extrinsic and intrinsic value networks and a family of policies from
  exploitative to exploratory.

## Exam angle

- Value iteration vs Q-learning: VI needs the full model because it averages over transitions,
  and it sweeps every state, so it needs no ε; Q-learning learns from sampled transitions and
  needs exploration.
- A network instead of a table when states are continuous or too many; why only the tabular case
  converges (the contraction argument above).
- Replay buffer: decorrelation and reuse; keeping only the last K transitions brings correlation
  and forgetting back. Target network: a fixed target; Polyak averaging is its smooth version.
- Double DQN cross-evaluates the two networks; TD3 takes the min of two critics, which
  underestimates ([07](07-advanced-ac.md)).
- Balancio with continuous state and command: DQN and Double DQN need a discrete action set
  (discretize the command); DDPG handles continuous actions directly.
- Q-learning with a greedy policy on a bandit: no exploration, so it can lock onto a bad arm.
- Gridworld with only a goal reward vs a per-step penalty: the penalty is a denser signal and
  learns faster; with only the goal reward, γ < 1 is what makes shorter paths better.
- DQN pseudocode (midterm Q6): $`y_j`$ is the regression target; γ = 0 gives $`y_j=r_j`$ and a myopic
  agent; ε = 0 is the greedy policy; the network maps a state to one Q value per action.

## Slide caveats

- T7-T9 p61 credits dueling networks to "Want et al."; it's Wang et al. 2016.

## Project

- Our action is continuous; DQN needs a grid of fractions, and its spacing must be finer than the
  precision we claim for π\*.
- With the model known, value iteration on a grid is the ground truth of the discrete problem
  ([09](09-optimal-control.md)).
