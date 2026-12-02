# 08 Exploration

T12-T13, the T14 buffer slot, bandits notebook, gSDE reading ("SDE 2020") · Refs: CS 285 L13 and
L14, Sutton & Barto ch. 2, Graesser ch. 10 · Prev [07](07-advanced-ac.md) · Next
[09](09-optimal-control.md) · [index](README.md)

## Core

- Hard environments: sparse or delayed rewards, or rewards weakly correlated with good actions,
  so credit over long tasks is hard (Montezuma's Revenge). Humans bring a prior model of the
  world; algorithms learn from data alone.
- Exploration vs exploitation: keep the best known action, or try others that may pay more, and
  maybe only later?
- Optimal exploration is tractable only in small problems: a bandit becomes a POMDP whose state
  is the belief over the arms' parameters, and solving it gives the optimal exploration policy.
  Quality is measured by regret, $`\mathrm{Reg}(T)=TE[r(a^*)]-\sum_tr(a_t)`$.
- Bandit: N arms with unknown $`p(r_i=1)=\theta_i`$.
- Optimism (UCB): $`a=\arg\max_a\hat\mu_a+C\sigma_a`$; UCB1 uses
  $`\hat\mu_a+\sqrt{2\ln T/N(a)}`$, with uncertainty shrinking with visits. In MDPs, a count-based
  bonus $`r^+(s,a)=r(s,a)+\mathcal B(N(s))`$, such as $`\sqrt{2\ln n/N}`$, $`\sqrt{1/N}`$, or $`1/N`$;
  plan with $`r^+`$. It plugs into PG, AC, or value methods.
- Counting in continuous spaces, where states never repeat: fit a density model $`p_\theta(s)`$
  and derive pseudo-counts. From $`p_\theta(s)=\hat N/\hat n`$ before a visit and
  $`p_{\theta'}(s)=(\hat N+1)/(\hat n+1)`$ after,
  $`\hat n=\frac{1-p_{\theta'}(s)}{p_{\theta'}(s)-p_\theta(s)}p_\theta(s)`$ and
  $`\hat N=\hat np_\theta(s)`$. The model must discriminate, not be accurate. Variants:
  #Exploration (hash codes, possibly from an autoencoder, then count), EX2 exemplar classifiers
  ($`p_\theta(s)=\frac{1-D_s(s)}{D_s(s)}`$), and novelty as a model's prediction error
  $`\|\hat f_\theta(s,a)-f^*(s,a)\|^2`$.
- Posterior (Thompson) sampling: sample a model from the posterior, act optimally for it, update.
  In deep RL, a distribution over Q functions is an ensemble trained on bootstrap subsets (or one
  network with several heads, more correlated); pick one at random and follow it.
- Information gain: $`IG(z,y|a)=E_y[\mathcal H(\hat p(z))-\mathcal H(\hat p(z)|y)|a]`$; the bandit
  version picks $`\arg\min_a\Delta(a)^2/g(a)`$, expected regret squared over gain. Approximations:
  prediction gain $`\log p_{\theta'}(s)-\log p_\theta(s)`$, VIME (KL between model posteriors
  before and after a transition), or the change in network parameters.
- No reward at all: propose goals (sampled from a latent space), learn to reach them, and skew
  goals toward rarely visited states to raise their entropy. Mutual information
  $`I(s_{t+1};a_t)=\mathcal H(s_{t+1})-\mathcal H(s_{t+1}|a_t)`$: many reachable states, each
  predictable given the action. State-marginal matching: $`\tilde r(s)=\log p^*(s)-\log p_\pi(s)`$
  makes the objective $`-D_{KL}(p_\pi\|p^*)`$, and a uniform $`p^*`$ gives maximal coverage.
- Program and readings: noisy nets (learned noise in the weights, part of Rainbow) and gSDE
  (Raffin et al. 2020) [reading]: exploration noise that is a function of the state's features,
  resampled every n steps, so exploration is smooth in time instead of white per-step jitter.

## Exam angle

- Q-learning needs exploration to keep visiting every (s, a); exact value iteration sweeps all
  states with the model and needs none.
- Adding exploration without changing the algorithm: a reward bonus.
- UCB exercise (counts 30/15/5, means 0.45/0.32/0.9 at n = 50): the bonuses $`\sqrt{2\ln50/N}`$
  are 0.51, 0.72, 1.25, so arm 3 (score 2.15) goes next; later picks depend on sampled outcomes.
- A $`\ln n`$ term grows for arms left alone, so every arm keeps being retried at a logarithmic
  rate: useful when the dynamics drift.

## Project

- The reward is dense, so there is no sparse-reward exploration problem; exploration is action
  noise. With costs each noisy action is a trade that pays them, so noise scale trades exploration
  against cost. Temporally correlated noise (gSDE), small noise, and deterministic evaluation are
  the course's tools.
