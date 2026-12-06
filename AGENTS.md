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

A change is ready for review when `uv run pre-commit run --all-files` and `uv run pytest` pass,
and done once its pull request is merged into `main`.

## Rules

- Everything is in English except the report (`report/`), which is written in Spanish.
- The assignment grades problem formulation and diagnosis, and both members must be able to
  defend everything in the oral exam. Before implementing anything big (a new feature, a
  modeling decision about the environment, reward, algorithm, or hyperparameters, or a change
  across several modules), run the [`grilling`](.agents/skills/grilling/SKILL.md) skill with the
  user, and write no code until they confirm you share the same understanding. Bug fixes, small
  refactors, and documentation fixes skip it.
- `main` only changes through pull requests, squash-merged once CI passes; never push to it. The
  steps are in [`CONTRIBUTING.md`](CONTRIBUTING.md#workflow).
- Open a pull request only once you understand every line of it, and write its description as
  if explaining the change to the reviewer in person, in plain language, following
  [the guidelines](CONTRIBUTING.md#pull-requests). If a part can't be explained simply, it isn't
  ready.
- Before every commit and every push, show the user exactly what goes in: the files, a plain
  summary of the change, the commit messages, and the target branch. Wait for their explicit
  OK; never commit or push on your own initiative.
- No coding-agent artifacts in the repo: plans, specs, task lists, progress notes, or scratch
  files from tools like Superpowers stay out of version control. Everything versioned is written
  for a human reader, plain and concise, without filler or boilerplate. If a document only makes
  sense to the agent that wrote it, it doesn't belong here.
- Commits and pull request titles follow Conventional Commits. The `commit-msg` hook validates
  commits; the title becomes the commit on `main`, and nothing checks it.
- Dependencies only through `uv add`; `uv.lock` is never edited by hand.
- Don't version `runs/`, checkpoints, videos, or compiled PDFs.
- Every relevant run is recorded in [`docs/experiment-log.md`](docs/experiment-log.md) with its
  commit and pull request.
