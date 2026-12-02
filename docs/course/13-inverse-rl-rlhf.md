# 13 Inverse RL and RLHF

T23, readings DeepSeek and OpenAI's "Learning from human preferences" · Refs: CS 285 L20 · Prev
[12](12-control-as-inference.md) · Next [14](14-sequence-models.md) · [index](README.md)

## Core

- Reward design is hard: trial and error, and even LQR and MPC weight matrices are hand-tuned.
  Inverse RL infers the reward an expert optimizes from its demonstrations, then trains on it:
  copy the intent, not the actions, so other situations or other goals can be optimized.
- Ill-posed: many rewards explain the same behavior. Rewards used to be linear in features,
  $`r_\psi=\psi^Tf(s,a)`$; deep IRL uses networks.
- Feature matching (Abbeel & Ng): find ψ so the policy's feature expectations match the expert's.
  Max-margin, as in SVMs: $`\psi^TE_{\pi^*}[f]\ge\max_{\pi\in\Pi}\psi^TE_\pi[f]+m`$, or with the
  margin replaced by a divergence $`D(\pi,\pi^*)`$ and $`\min\frac12\|\psi\|^2`$. Hard constraints,
  and no guarantee the resulting policy resembles the expert.
- MaxEnt IRL (Ziebart 2008), on the optimality model of [12](12-control-as-inference.md):
  maximize $`\frac1N\sum_ir_\psi(\tau_i)-\log Z`$ with $`Z=\int p(\tau)\exp(r_\psi(\tau))d\tau`$, the
  partition function, which accounts for the low-reward behavior demos never show. Gradient:
  $`E_{\pi^*}[\nabla_\psi r_\psi]-E_{p(\tau|\mathcal O,\psi)}[\nabla_\psi r_\psi]`$, expert samples
  minus the soft-optimal policy for the current reward, whose visitation is
  $`\mu_t(s,a)\propto\beta_t(s,a)\alpha_t(s)`$. Exact only for small discrete MDPs with known
  dynamics, and it solves an RL problem per gradient step.
- Guided cost learning (Finn et al. 2016): only a few policy steps per reward step, with
  importance weights $`w_j=\exp(r_\psi(\tau_j))/\pi(\tau_j)`$ correcting the sample expectation.
- It's a GAN: the policy is the generator and the reward the discriminator,
  $`D_\psi(\tau)=\frac{\frac1Z\exp r_\psi(\tau)}{\prod_t\pi_\theta(a_t|s_t)+\frac1Z\exp r_\psi(\tau)}`$;
  at the optimum $`\pi_\theta(\tau)\propto p(\tau)\exp r_\psi(\tau)`$.
- RLHF (program, T24 slides, readings): learn a reward model from pairwise human preferences,
  $`p(a_1\succ a_2)=\frac{\exp r_\psi(a_1)}{\exp r_\psi(a_1)+\exp r_\psi(a_2)}`$, a supervised
  problem (Bradley-Terry), then optimize the language-model policy against it with PG and a KL
  leash to the reference model (Christiano et al. 2017). DeepSeek [reading, inferred to be R1
  and its GRPO]: advantages normalized within a group of samples for the same prompt, no critic,
  rewards that can be checked by rules.

## Exam angle

- IRL vs imitation; why Z is needed; guided cost learning and the GAN view; how RLHF builds its
  reward.

## Project

- The reward is the objective itself (the log-return), so there is nothing to infer.
