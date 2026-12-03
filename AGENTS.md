# AGENTS.md

Final project for the Reinforcement Learning course at Universidad de San Andrés. An RL agent
splits wealth between a risky asset and a risk-free one: without costs it must recover Merton's
analytical fraction, and with proportional costs it must learn the no-trade band. Assignment:
[`docs/assignment.md`](docs/assignment.md).

The conventions live in [`CONTRIBUTING.md`](CONTRIBUTING.md) and are followed without exception.

Course context lives in [`docs/course/`](docs/course/README.md): every topic the course covered,
in order, with what the professors graded and how it maps to this project. Before a modeling
decision, the report, or oral prep, read its index and the files it points to.

## Deadlines

- **Submission:** Sunday, December 6, 2026, at 23:59 (Buenos Aires time): report, code, and
  supporting material.
- **Oral defense:** Monday, December 14, 2026.

Weigh every proposal against the time left, and say so when a plan doesn't fit before the
submission.

## Commands

```bash
uv sync                              # environment
uv run pre-commit run --all-files    # formatting, linting, type checking, and the other hooks
uv run pytest                        # tests
tectonic report/main.tex             # report
```

A change is done when `uv run pre-commit run --all-files` and `uv run pytest` pass.

## Rules

- Everything is in English except the report (`report/`), which is written in Spanish.
- The assignment grades problem formulation and diagnosis, and both members must be able to
  defend everything in the oral exam. For modeling decisions (environment, reward, algorithm,
  hyperparameters), propose the options with their trade-offs before implementing.
- Commits follow Conventional Commits; the `commit-msg` hook validates them.
- Dependencies only through `uv add`; `uv.lock` is never edited by hand.
- Don't version `runs/`, checkpoints, videos, or compiled PDFs.
- Every relevant run is recorded in [`docs/experiment-log.md`](docs/experiment-log.md) with its
  commit.
