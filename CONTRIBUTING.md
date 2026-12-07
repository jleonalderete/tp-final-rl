# Contributing

How we work in this repo. The tools enforce almost everything; this file explains why, and
covers what can't be automated.

## Language

Everything is in English: code, comments, docstrings, documentation, commit messages, and
issues. The only exception is the report (`report/`), which is written in Spanish.

## Setup

```bash
uv sync                      # .venv with Python 3.14 and all dependencies, dev tools included
uv run pre-commit install    # pre-commit and commit-msg hooks, once per clone
```

The report needs [Tectonic](https://tectonic-typesetting.github.io/) (or any LaTeX
distribution with `latexmk`).

## Workflow

`main` only changes through pull requests. A GitHub ruleset enforces it: no direct pushes or
force-pushes to `main`, squash merge only, and a PR merges only when CI passes on a branch up to
date with `main`.

1. Branch from an up-to-date `main`, named `<type>/<short-description>` with the commit types
   below: `git switch main && git pull && git switch -c feat/no-trade-band`.
2. Commit on the branch; the hooks run on every commit.
3. Push the branch and open a PR against `main`, following [Pull requests](#pull-requests).
4. If `main` moves, bring the branch up to date by merging `main` into it (the **Update branch**
   button does it) rather than rebasing: rebasing rewrites the hashes the experiment log cites.
5. Once CI is green, **Squash and merge**. The PR becomes a single commit on `main`, titled with
   the PR title and its number, and GitHub deletes the branch.

- CI runs the same hooks as pre-commit, runs the tests, and builds the report on every PR and
  every push to `main`. If CI goes red on `main`, fix it before anything else.
- Don't skip hooks with `--no-verify`. If a hook gets in the way, discuss it and change the
  configuration for both of us.

## What runs on each commit

| Hook                        | What it does                                                                                                            |
| --------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| `pre-commit-hooks`          | Trailing whitespace, end of file, LF line endings, valid YAML and TOML, files over 1 MB, conflict markers, private keys |
| `uv-lock`                   | Keeps `uv.lock` in sync with `pyproject.toml`                                                                           |
| `ruff check`, `ruff format` | Python linting with autofix, and formatting                                                                             |
| `basedpyright`              | Type checking                                                                                                           |
| `pyproject-fmt`             | Canonical formatting of `pyproject.toml`                                                                                |
| `prettier`                  | Formatting of Markdown, YAML, and JSON                                                                                  |
| `actionlint`, `zizmor`      | Errors and security issues in the GitHub Actions workflows                                                              |
| `conventional-pre-commit`   | Commit message format                                                                                                   |

Hooks that fix things themselves (formatting, whitespace) stop the commit and leave their changes
in the working tree: review them, `git add`, and commit again.

## Commits

[Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/), with the description in
the imperative mood, lowercase, and without a trailing period:

```text
<type>(<optional scope>): <description>
```

| Type       | Use it for                                                     |
| ---------- | -------------------------------------------------------------- |
| `feat`     | New functionality: environment, agent, metric, training script |
| `fix`      | A bug fix                                                      |
| `docs`     | Report, README, experiment log, and other documentation        |
| `test`     | New or corrected tests                                         |
| `refactor` | Code changes that don't change behavior                        |
| `perf`     | Performance improvements                                       |
| `build`    | Dependencies, `pyproject.toml`, `uv.lock`                      |
| `ci`       | GitHub Actions                                                 |
| `chore`    | Maintenance that fits none of the above, like hooks and config |
| `style`    | Formatting only; rarely needed, since the hooks do it          |
| `revert`   | Reverting an earlier commit                                    |

Suggested scopes, not mandatory: `env`, `agent`, `train`, `eval`, `plots`, `report`, `log`.

```text
feat(env): add proportional transaction costs
fix(train): seed the evaluation environment
docs(report): write the environment specification
build: add stable-baselines3
```

The hook validates every commit on a branch. Only the PR title reaches `main`, as the message of
its squash commit, so the title follows this format too, and no hook checks it.

## Pull requests

A PR is how the other member learns what changed, and both of us must be able to defend every
line of it in the oral exam. Its author, person or agent, must understand the whole change
before opening it, and the description should read like the author explaining the change to the
reviewer in person.

- One PR is one logical change. It becomes a single commit on `main`, which the report's
  diagnostic case may cite, so it has to make sense on its own. If the title needs an "and",
  it's probably two PRs.
- The description follows the [template](.github/pull_request_template.md): why, what changed,
  the decisions made, how it was verified, and what to review closely.
- Plain language and short sentences. Explain why before how. The first time a module, concept,
  or parameter appears, say in a few words what it is.
- Give the numbers that matter and link the rest; don't narrate the diff file by file or paste
  logs.
- If a part can't be explained simply, the PR isn't ready.

## Code

- Python 3.14, and everything typed: every function signature, tests included, and any variable
  the checker can't infer precisely, such as an empty container. ruff's `ANN` rules enforce the
  signatures and basedpyright, in `standard` mode, checks the rest. No `Any` in signatures
  outside tests, which use it for deliberately invalid input. Prefer precise types: frozen
  dataclasses for structured data and `NDArray[np.float64]` for arrays.
- Clean code: small functions with one job, names that say what a value is (with its units when
  they matter), and no dead code, commented-out code, or debugging leftovers.
- Formatting and linting with ruff, 100-character lines.
- Google-style docstrings on everything public. They say what the code does, what each argument
  is, and what it returns or raises, with units and shapes where they matter and the reason when
  it isn't obvious. They don't restate the signature.
- Comments explain why, and only where the code can't say it. Code, docstrings, and comments
  stand on their own: no references to internal project material such as sprint plans and their
  steps, the proposal, grilling questions, PR or issue numbers, conversations, agent sessions,
  or earlier versions of the code. That history belongs in commits and PRs. Citing a paper or a
  book for a result is fine.
- Randomness always through a seeded `numpy.random.Generator`, never global state
  (`np.random.seed`): runs must be reproducible.
- Paths with `pathlib`.
- Tests in `tests/` with pytest. They should check properties that matter (for example, that
  without costs the constant Merton policy beats other fractions), not that the code merely
  runs.
- Dependencies with `uv add <package>` or `uv add --dev <package>`; never edit `uv.lock` by
  hand.

## Experiments

- Run from a clean commit, so the hash reproduces the result. Squash merging leaves branch
  commits off `main`, but GitHub keeps each one under its PR: record the short hash together
  with the PR number, and recover it with `git fetch origin pull/<N>/head`. Don't force-push a
  branch after citing one of its commits.
- Each run writes to `runs/YYYY-MM-DD_<description>/`, which isn't versioned.
- Every run, training or evaluation, logs its metrics to TensorBoard in its run directory, and
  results are inspected there with `uv run tensorboard --logdir runs`. No ad hoc plotting
  scripts or loose images to look at a run.
- Every run that teaches something, failed ones included, goes into
  [`docs/experiment-log.md`](docs/experiment-log.md) with its commit and PR. The report's
  Development section and diagnostic case come from there, and reconstructing it at the end
  doesn't work.
- matplotlib is only for the final report figures, which are generated by code into
  `report/figures/` and versioned. Prefer vector PDF.

## Report

- Written in Spanish.
- One sentence per line in the `.tex` files: diffs show which sentence changed, and conflicts
  between us are rare.
- One section per file in `report/sections/`.
- Citations with `\citet` or `\citep` against `report/references.bib`.
- Up to 10 pages, not counting the AI use declaration, which starts on a new page at the end.
- Run `tectonic report/main.tex` before pushing report changes; CI builds it anyway and uploads
  the PDF as an artifact.

## Tool versions

- Python, ruff, basedpyright, pytest, and pre-commit are pinned in `uv.lock`. The ruff and
  basedpyright hooks use that same version through `uv run`, so the editor, the hook, and CI
  agree.
- The other hooks are pinned in `.pre-commit-config.yaml`.
- GitHub Actions are pinned by commit SHA, with the version in a comment, so nobody can change
  what CI runs by moving a tag.
- To update: `uv lock --upgrade` and `uv run pre-commit autoupdate`, in a separate `build:` PR.
