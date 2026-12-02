# 06 Advanced policy gradients: natural gradient, TRPO, PPO

T10, PPO reading · Refs: CS 285 L9, Graesser ch. 7, Spinning Up PPO · Prev
[05](05-value-methods.md) · Next [07](07-advanced-ac.md) · [index](README.md)

## Core

- PG as a soft policy iteration: policy iteration jumps to the greedy action, PG moves toward it.
  Performance difference:
  $`J(\theta')-J(\theta)=E_{\tau\sim p_{\theta'}}[\sum_t\gamma^tA^{\pi_\theta}(s_t,a_t)]`$.
- The catch: that expectation is over the new policy's states. Importance-weight the actions and
  keep the old policy's states, giving the surrogate
  $`\bar A(\theta')=\sum_tE_{s_t\sim p_\theta}E_{a_t\sim\pi_\theta}[\frac{\pi_{\theta'}}{\pi_\theta}\gamma^tA^{\pi_\theta}(s_t,a_t)]`$.
- Valid while the policies are close: if $`|\pi_{\theta'}-\pi_\theta|\le\epsilon`$, then
  $`|p_{\theta'}(s_t)-p_\theta(s_t)|\le2\epsilon t`$, and the objective's error is at most
  $`\sum_t2\epsilon tC`$ with $`C\in O(Tr_{max})`$, or $`O(r_{max}/(1-\gamma))`$ with discounting.
  Pinsker, $`|\pi'-\pi|\le\sqrt{\frac12D_{KL}(\pi'\|\pi)}`$, lets us bound the KL instead.
- Enforcing the constraint: dual gradient ascent on the Lagrangian; or linearize,
  $`\theta'=\arg\max\nabla\bar A^T(\theta'-\theta)`$ subject to $`D_{KL}\le\epsilon`$. At θ' = θ the
  surrogate's gradient is the ordinary PG, so the only difference is the constraint: a Euclidean
  ball (vanilla PG) treats all parameters alike, a KL ball weighs each by how much it changes the
  policy.
- Natural gradient: $`D_{KL}\approx\frac12\Delta\theta^TF\Delta\theta`$ with F estimated from
  samples; $`\theta'=\theta+\alpha F^{-1}\nabla J`$,
  $`\alpha=\sqrt{2\epsilon/(\nabla J^TF^{-1}\nabla J)}`$.
- TRPO: the natural-gradient step under the KL bound, with a backtracking line search and
  conjugate gradient to apply $`F^{-1}`$ without forming F.
- PPO, first order. Penalty:
  $`\max E[\frac{\pi_\theta}{\pi_{old}}\hat A-\beta D_{KL}(\pi_{old},\pi_\theta)]`$ with β adapted.
  Clip: $`\max E[\min(\rho\hat A,\ \mathrm{clip}(\rho,1-\epsilon,1+\epsilon)\hat A)]`$ with
  $`\rho=\pi_\theta/\pi_{old}`$. No KL, no Fisher matrix, no line search; as good as TRPO or better;
  the most used today.
- PPO-Clip loop (Spinning Up): collect with $`\pi_k`$; compute rewards-to-go and advantages (GAE)
  with $`V_{\phi_k}`$; several epochs of minibatch Adam on the clip objective; fit V by MSE.

## Exam angle

- Euclidean vs KL distance between policies.
- PPO penalty vs clip: the penalty needs a KL estimate and β adaptation; clip is one line,
  cheaper, and the default; both are first order, unlike TRPO's second-order step.

## Slide caveats

- T10 p17-18 write the step size as $`\sqrt{2\epsilon/(\nabla J^TF\nabla J)}`$; the denominator
  has $`F^{-1}`$. TRPO's "extra coefficient" is the line search's backtracking factor.

## Project

- PPO is the default for a continuous Gaussian policy, and the calendar first planned a "TP Final
  PPO". Knobs that matter with a flat objective: rollout batch (steps per env × envs), GAE λ,
  epochs and clip range (how far each update moves the policy), initial log-std, entropy
  coefficient.
