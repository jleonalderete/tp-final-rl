# 07 Advanced actor-critic: DDPG, TD3, SAC

T11, DDPG slides in T7-T9, tutorial 5, readings DDPG, TD3, SAC · Refs: Spinning Up DDPG, TD3, SAC
· Prev [06](06-advanced-pg.md) · Next [08](08-exploration.md) · [index](README.md)

## Core

- DDPG: Q-learning for continuous actions with a deterministic actor
  $`\mu_\theta(s)\approx\arg\max_aQ(s,a)`$. The critic regresses on
  $`y=r+\gamma Q_{\phi'}(s',\mu_{\theta'}(s'))`$ (Bellman MSE); the actor ascends
  $`\nabla_aQ_\phi(s,a)|_{a=\mu(s)}\nabla_\theta\mu_\theta(s)`$. Replay buffer, Polyak target
  networks, exploration by noise added to the action (needs enough early on). Weak points:
  overestimation (one Q), sensitivity to buffer size, batch size, and learning rate, and
  instability that grows with the system's complexity.
- TD3 (Fujimoto et al. 2018): (1) clipped double Q,
  $`y=r+\gamma\min_{i=1,2}Q_{\phi'_i}(s',\tilde a)`$, used by both critics (underestimating is
  better than overestimating); (2) delayed actor and target updates, every d critic updates, with
  Polyak τ; (3) target policy smoothing,
  $`\tilde a=\mu_{\theta'}(s')+\mathrm{clip}(\mathcal N(0,\sigma),-c,c)`$, so similar actions get
  similar values.
- SAC (Haarnoja et al. 2018): maximize reward plus entropy,
  $`J=\sum_tE[r(s_t,a_t)+\alpha\mathcal H(\pi(\cdot|s_t))]`$; α trades return against randomness,
  and α = 0 is standard RL. Soft backup $`Q(s,a)=r+\gamma E[V(s')]`$ with
  $`V(s)=E_{a\sim\pi}[Q(s,a)-\alpha\log\pi(a|s)]`$. Improvement step:
  $`\pi_{new}=\arg\min_{\pi'\in\Pi}D_{KL}(\pi'(\cdot|s)\,\|\,\exp(Q(s,\cdot)/\alpha)/Z(s))`$, which
  provably improves every (s, a) in the tabular case. In practice: two Q networks with the min, a
  reparameterized tanh-Gaussian actor, Polyak targets. The original also learned V; later
  versions drop it and tune α automatically toward a target entropy.
- SAC's aims: off-policy sample efficiency with stability, and less hyperparameter tuning than
  DDPG. The theory behind the entropy term: [12](12-control-as-inference.md).

## Exam angle

- Midterm Q4: in $`\pi^*=\arg\max_\pi E[\sum_t\gamma^t(R+\alpha\mathcal H(\pi(\cdot|s_t)))]`$, γ
  discounts, R is the reward, α the temperature, and H the policy's entropy at $`s_t`$. The entropy
  term keeps exploring and prevents premature determinism.
- Which algorithm for continuous control, and why not DQN.

## Project

- SAC is sample efficient, but maximum entropy keeps actions noisy, and with costs each noisy
  action is a trade that pays them: it works against a no-trade band. Evaluate the mean action
  and watch α.
- TD3's deterministic actor matches the band's deterministic structure; its exploration noise
  only affects data collection.
- tanh squashing bounds the fraction; keep π\* well inside the bounds.
