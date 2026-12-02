# 14 RL with sequence models and partial observability

T24, Decision Transformer reading · Refs: CS 285 L21 · Prev [13](13-inverse-rl-rlhf.md) · Next
[15](15-transfer-meta.md) · [index](README.md)

## Core

- If what we observe isn't Markov, the theory so far breaks, and the "state" must include past
  observations. With full observability a deterministic optimal policy always exists; with
  partial observability the optimal policy may have to be stochastic.
- Policy gradient works on observations: its derivation never assumes Markov, only the chain rule
  of probabilities. Value functions of observations aren't Markov, so methods that bootstrap on
  them are biased; use Monte Carlo returns. CS 285 adds that V(o) as a plain baseline stays
  unbiased; the slide is stricter.
- Value-based methods fail for the same reason, and Q-learning aims at a deterministic optimal
  policy that may not exist. Model-based fails too: $`p(o'|o,a)`$ isn't Markov, unless the hidden
  part is irrelevant to what we control.
- Fixes: (1) state-space models learned from observations, VAE-style, with
  $`p(z_{t+1}|z_t,a_t)`$, $`p(o_t|z_t)`$, $`q(z_t|o_{1:t})`$; (2) history as the state,
  $`s_t=(o_1,\dots,o_t)`$, with $`Q(o_{1:t},a)`$. Finite windows fail when memory must be long
  (mazes); use RNNs, LSTMs, or transformers. Replay must then store sequences (memory-heavy) or
  the recurrent hidden states (R2D2).
- Language models: the state is the token prefix, the action the next token, and the reward
  comes from a preference model ([13](13-inverse-rl-rlhf.md)), optimized with importance-weighted
  PG over sampled batches. Dialogue: the right answer may take several turns, so value-based
  methods; an action is a whole utterance (a huge, embedded action space) or a word (a very long
  horizon).
- Decision Transformer [reading]: offline RL as supervised sequence modeling conditioned on the
  return-to-go.

## Exam angle

- Which families survive partial observability and why: PG with Monte Carlo returns yes;
  bootstrapped values, Q-learning, and naive dynamics models no.

## Project

- Without costs, i.i.d. returns need no memory. With costs, the pre-trade fraction is the
  memory, and it goes into the observation. With a finite horizon, time-to-go must be observed,
  or the episode end handled with the truncation-vs-termination distinction ("Time Limits in
  RL", Pardo et al. 2018, a suggested final topic). Stochastic volatility, if added, would need
  history or a volatility estimate in the observation.
