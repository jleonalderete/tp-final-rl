# Glossary: the course's Spanish terms, and notation

For writing the report in Spanish with the terms the course used. · [index](README.md)

## Terms

| English                            | Course's Spanish                                |
| ---------------------------------- | ----------------------------------------------- |
| reinforcement learning             | aprendizaje por refuerzo, aprendizaje reforzado |
| agent, environment                 | agente, entorno (ambiente)                      |
| state, observation, action, reward | estado, observación, acción, recompensa         |
| trajectory, episode, horizon       | trayectoria, episodio, horizonte                |
| transition probability             | probabilidad de transición                      |
| Markov decision process (MDP)      | proceso de decisión markoviano                  |
| partially observable MDP           | proceso de decisión markoviano parc. observable |
| policy, optimal policy             | política, política óptima                       |
| return, reward-to-go               | retorno, recompensa a futuro                    |
| discount factor                    | factor de descuento                             |
| value function, Q function         | función de valor, función Q                     |
| advantage function                 | función de ventaja                              |
| generalized advantage estimation   | función de ventaja generalizada                 |
| n-step returns                     | recompensa a n pasos                            |
| bootstrapped estimate              | estimación con bootstrap                        |
| policy gradient                    | gradiente de política                           |
| natural gradient                   | gradiente natural                               |
| covariant policy gradient          | gradiente de política covariante                |
| importance sampling                | muestreo de importancia                         |
| actor-critic                       | actor-crítico                                   |
| value iteration, policy iteration  | iteración de valor, iteración de política       |
| replay buffer                      | buffer de repetición de experiencias            |
| target network                     | red objetivo                                    |
| overestimation                     | sobreestimación                                 |
| exploration, exploitation          | exploración, explotación                        |
| regret                             | arrepentimiento                                 |
| optimistic exploration (UCB)       | exploración optimista                           |
| posterior (Thompson) sampling      | muestreo posterior                              |
| information gain                   | ganancia de información                         |
| imitation learning                 | aprendizaje por imitación                       |
| behavioral cloning                 | clonación de comportamiento                     |
| distribution shift                 | desplazamiento en la distribución               |
| model-free, model-based            | sin modelo, basado en modelo                    |
| optimal control                    | control óptimo                                  |
| open loop, closed loop             | lazo abierto, lazo cerrado                      |
| collocation                        | método de colocación                            |
| cross-entropy method               | método de entropía cruzada                      |
| Monte Carlo tree search            | árbol de búsqueda Monte Carlo                   |
| aleatoric, epistemic uncertainty   | incerteza aleatoria, epistémica                 |
| latent space                       | espacio latente                                 |
| inverse RL                         | aprendizaje por refuerzo inverso                |
| optimality variables               | variables de optimalidad                        |
| partition function                 | función de partición (normalizador)             |
| domain adaptation                  | adaptación de dominio                           |
| entropy, KL divergence             | entropía, divergencia de Kullback-Leibler       |
| transaction costs, no-trade band   | costos de transacción, banda de no-transacción  |
| diagnostic case study              | caso de estudio de diagnóstico                  |
| discriminating experiment          | experimento discriminante                       |

The course keeps many English terms as is: on-policy, off-policy, baseline, offline RL, transfer
learning, meta learning, domain randomization, replay buffer, PPO-Clip, zero-shot.

## Notation

- Theory slides follow CS 285: t = 1..T, $`r(s_t,a_t)`$, $`p(s_{t+1}|s_t,a_t)`$,
  $`\pi_\theta(a_t|s_t)`$ or $`\pi_\theta(a_t|o_t)`$, $`p_\theta(\tau)`$, $`J(\theta)`$,
  $`\hat Q_{i,t}`$ for the reward-to-go of sample i, $`\hat V_\phi`$, $`\hat A`$.
- Practical decks and exercise guides follow Sutton & Barto: t from 0, action $`A_t`$ yields
  $`R_{t+1}`$ and $`S_{t+1}`$, $`p(s',r|s,a)`$, $`G_t=R_{t+1}+\gamma G_{t+1}`$, $`v_\pi`$, $`q_\pi`$.
- In this project π also names the risky fraction (π\* is Merton's fraction) and ε the round-trip
  cost; say which meaning applies whenever both a policy and a fraction appear.
