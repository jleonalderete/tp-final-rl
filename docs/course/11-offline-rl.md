# 11 Offline RL

T21, readings IQL and RLVS 2021 tips · Refs: CS 285 L15 · Prev [10](10-model-based.md) · Next
[12](12-control-as-inference.md) · [index](README.md)

## Core

- Setup: a fixed dataset $`D=\{(s,a,s',r)\}`$ from an unknown behavior policy $`\pi_\beta`$, unknown
  dynamics, no further interaction. Saves the cost and the real-world risk of testing new
  policies.
- Goal: the best policy the data supports. RL can still generalize and combine pieces of
  trajectories, but not far beyond what the data covers.
- The core problem is distribution shift on actions. Q-learning's target evaluates $`Q(s',a')`$ at
  actions the new policy picks; where data is missing Q is overestimated, and a greedy max picks
  exactly those errors.
- Importance sampling: trajectory ratios $`\pi_\theta(\tau)/\pi_\beta(\tau)`$ have variance
  exponential in T. Split into the probability of reaching $`s_t`$ (droppable if the policy changes
  little: small KL, clipping) and the future part, which only stays bounded with a value
  function.
- Doubly robust estimator (Jiang & Li 2016):
  $`\bar V_{DR}=\hat V(s_t)+\rho_t(r_t+\gamma\bar V'_{DR}-\hat Q(s_t,a_t))`$, unbiased with lower
  variance. Marginal importance sampling weights state-action occupancies,
  $`w(s,a)=d^{\pi_\theta}(s,a)/d^{\pi_\beta}(s,a)`$; mostly for evaluating a policy, not learning.
- Staying close to $`\pi_\beta`$ avoids the shift but forbids improvement. KL constraints, in the
  update or as a reward penalty $`r-D(\pi,\pi_\beta)`$, are easy but crude; support constraints
  (only actions the data takes often) are better and harder.
- AWAC and AWR: the constrained optimum is $`\pi^*\propto\pi_\beta\exp(A/\lambda)`$, so the update
  is imitation of the good actions only.
- IQL (Kostrikov et al. 2021) [reading]: fit V by expectile regression on Q over dataset actions
  only, so Q is never queried out of distribution; extract the policy by advantage-weighted
  imitation.
- CQL (Kumar et al. 2020): push Q down on the policy's actions and up on the data's: a
  conservative estimate.
- Model-based offline: the model is only valid near the data, and without exploration unseen
  states look too good; penalize uncertainty, $`\tilde r=r-\lambda u(s,a)`$.

## Exam angle

- Midterm Q2: a huge buffer from a random policy and no new samples: Q-learning, because it's
  off-policy and learns the optimal Q from any data with enough coverage, while PG is on-policy
  and would need importance weights with exploding variance. Caveat: overestimation on unseen
  actions, which CQL and IQL address.

## Project

- Backtesting on historical returns isn't offline RL's hard case: at our size, trades don't move
  prices, so returns are exogenous and any policy can be replayed exactly on the same paths. The
  limits are a single path, few years, and non-stationarity ([15](15-transfer-meta.md)).
