# 02 Imitation learning

T2, P1 · Refs: CS 285 L2 · Prev [01](01-foundations.md) · Next [03](03-policy-gradient.md) ·
[index](README.md)

## Core

- Behavioral cloning: collect (o, a) pairs from an expert and fit $`\pi_\theta(a|o)`$ by supervised
  learning. ALVINN (1989): 30x32 image, a small network, steering output; "severely limited". The
  2016 trail-following drone: three cameras give labels for free, with the side views labeled
  with the corrective turn.
- Why it fails: supervised learning assumes i.i.d. samples, but a slightly wrong action changes
  the next state. Training states come from $`p_{data}(o)`$ and test states from
  $`p_{\pi_\theta}(o)`$: distribution shift.
- Bound (T2): if the policy errs with probability at most ε on training-distribution states, and
  one error leads to states where it keeps erring (pessimistic: errors are fatal and permanent),
  the expected number of mistakes over T steps is O(εT²). Errors compound quadratically with the
  horizon.
- Data fixes: add mistakes with corrective labels, and augment data so that slightly different
  states get the right action (what the side cameras do).
- DAgger: train on expert data; run the policy to collect new states; have the expert label them
  (the expensive step); aggregate; repeat. The training distribution converges to the policy's.
- Why experts are hard to fit: non-Markov behavior (add history with RNNs, LSTMs, or transformers,
  at the risk of causal confusion) and multimodal behavior (mixtures of Gaussians, diffusion
  models, or autoregressive discretization one action dimension at a time).
- Goal-conditioned BC: relabel each trajectory with the state it reached as its goal; random
  policies give varied data; distribution shift gets worse.
- Limits: lots of data, actions that can't be labeled correctly, testing that may be unsafe, and
  humans in the loop.

## Exam angle

- Why BC degrades with the horizon, what DAgger changes and what it costs, and the fixes for
  multimodal or non-Markov experts.

## Project

- Not used. The compounding-error argument returns in model-based RL ([10](10-model-based.md))
  and offline RL ([11](11-offline-rl.md)).
