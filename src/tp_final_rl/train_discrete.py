"""Train value-based agents with discrete actions and score them against the exact band.

DQN and QR-DQN pick among discrete actions (see ``discrete_actions``) on the monthly
ten-year market with proportional costs. Three commands:

- ``run`` trains one agent.
- ``sweep`` trains every combination of action set, algorithm, cost, and seed in parallel.
- ``aggregate`` summarizes the final scores of a sweep across seeds.

Every run evaluates the deterministic policy at fixed intervals and at the end: band error
on a grid of states, inaction inside the exact band of the first step, and the paired
log-growth gap with the exact band on 512 shared market paths.
"""

import argparse
import csv
import json
import multiprocessing
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from pathlib import Path

import numpy as np
import torch
from gymnasium import Env
from gymnasium.wrappers import TransformReward
from sb3_contrib import QRDQN
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from tp_final_rl.band_metrics import (
    TargetPolicy,
    band_error,
    band_policy,
    grid_targets,
    growth_gap,
    inaction_share,
    merton_error,
    near_band_error,
    reversal_variation,
    terminal_log_growth,
)
from tp_final_rl.discrete_actions import ActionSet, DiscreteActions, action_targets
from tp_final_rl.dp import BandSolution, solve_band
from tp_final_rl.env import MONTHLY_TEN_YEARS, FloatArray, PortfolioConfig, PortfolioEnv

COSTS = (0.0, 0.001, 0.005, 0.01)
"""Proportional costs per side in the sweep."""

SEEDS = (11, 22, 33, 44, 55)
"""Training seeds in the sweep."""

REWARD_SCALE = 1_000.0
"""Training reward multiplier, as in the SAC runs: monthly log growth is of order 1e-3."""

QUANTILES = 50
"""Quantiles of the QR-DQN return distribution, instead of the library's 200.

The quantile loss compares every pair of quantiles, so its cost grows with their square;
200 makes a CPU run about 12 times slower than 50.
"""

TEST_PATHS = 512
TEST_SEED = 20261206
"""Seed of the generator that draws one market seed per shared test path."""

_THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


class Algorithm(StrEnum):
    """Value-based learning algorithm."""

    DQN = "dqn"
    QRDQN = "qrdqn"


@dataclass(frozen=True, slots=True)
class ComputeSettings:
    """Settings that trade compute for speed; the same for every run of a sweep.

    They change what the agent learns, so a sweep fixes them before it starts. Everything
    else takes the library's defaults, except the network size, the discount, and the
    number of QR-DQN quantiles.

    Attributes:
        environments: Environments stepped in parallel; each counts as one decision.
        batch_size: Transitions per gradient step.
        train_freq: Vectorized environment steps between training phases.
        gradient_steps: Gradient steps per training phase.
    """

    environments: int = 1
    batch_size: int = 32
    train_freq: int = 4
    gradient_steps: int = 1


@dataclass(frozen=True, slots=True)
class RunSpec:
    """One training run of a sweep.

    Attributes:
        action_set: Discrete action set.
        algorithm: Learning algorithm.
        cost: Proportional cost per side.
        seed: Seed of the networks, the exploration, and the training market.
    """

    action_set: ActionSet
    algorithm: Algorithm
    cost: float
    seed: int

    @property
    def name(self) -> str:
        """Return the run's directory, relative to the sweep directory."""
        basis_points = round(self.cost * 10_000)
        return f"{self.action_set}_{self.algorithm}/cost_{basis_points}bp_seed_{self.seed}"


def training_config(cost: float) -> PortfolioConfig:
    """Return the training market: random initial fraction and the control variate."""
    return replace(evaluation_config(cost), control_variate=True)


def evaluation_config(cost: float) -> PortfolioConfig:
    """Return the evaluation market: random initial fraction, rewards are log growth."""
    return replace(MONTHLY_TEN_YEARS, cost=cost, random_initial_fraction=True)


def build_model(
    spec: RunSpec, settings: ComputeSettings, device: str, tensorboard_log: Path | None
) -> DQN | QRDQN:
    """Build an undiscounted value-based agent on the wrapped training environment.

    The environment terminates at the horizon and observes the remaining time, so the
    last transition does not bootstrap and earlier ones see how much episode is left.

    Args:
        spec: Run to build.
        settings: Compute settings shared by the sweep.
        device: Torch device for the networks.
        tensorboard_log: Directory for the library's own training curves, if any.

    Returns:
        An untrained agent with two hidden layers of 32 units.
    """
    config = training_config(spec.cost)

    def make_env() -> Env[FloatArray, np.int64]:
        env = DiscreteActions(PortfolioEnv(config), spec.action_set)
        return TransformReward(env, lambda reward: float(reward) * REWARD_SCALE)

    if spec.algorithm is Algorithm.DQN:
        model_class, network = DQN, {"net_arch": [32, 32]}
    else:
        model_class, network = QRDQN, {"net_arch": [32, 32], "n_quantiles": QUANTILES}
    return model_class(
        "MlpPolicy",
        DummyVecEnv([make_env] * settings.environments),
        device=device,
        seed=spec.seed,
        gamma=1.0,
        batch_size=settings.batch_size,
        train_freq=settings.train_freq,
        gradient_steps=settings.gradient_steps,
        policy_kwargs=network,
        tensorboard_log=str(tensorboard_log) if tensorboard_log is not None else None,
    )


def agent_policy(model: DQN | QRDQN, action_set: ActionSet, max_fraction: float) -> TargetPolicy:
    """Return the agent's deterministic policy as target fractions."""

    def policy(observations: FloatArray) -> FloatArray:
        actions, _ = model.predict(observations, deterministic=True)
        return action_targets(action_set, np.asarray(actions), observations[:, 0], max_fraction)

    return policy


class BandEvaluation(BaseCallback):
    """Score the deterministic policy against the exact band during training.

    Args:
        spec: Run being trained, for its action set and cost.
        directory: Run directory; scores are appended to ``metrics.csv`` there.
        interval: Decisions between evaluations.
    """

    def __init__(self, spec: RunSpec, directory: Path, interval: int) -> None:
        super().__init__()
        self.spec = spec
        self.directory = directory
        self.interval = interval
        self.config = evaluation_config(spec.cost)
        self.solution: BandSolution = solve_band(self.config)
        self.seeds = [
            int(seed) for seed in np.random.default_rng(TEST_SEED).integers(0, 2**63, TEST_PATHS)
        ]
        self.band_growth = terminal_log_growth(band_policy(self.solution), self.config, self.seeds)
        self._recorded_at = 0

    def _on_step(self) -> bool:
        if self.num_timesteps - self._recorded_at >= self.interval:
            self.record()
        return True

    def _on_training_end(self) -> None:
        if self.num_timesteps != self._recorded_at:
            self.record()

    def record(self) -> None:
        """Evaluate the current policy, log it to TensorBoard, and append it to the CSV."""
        assert isinstance(self.model, (DQN, QRDQN))
        self._recorded_at = self.num_timesteps
        policy = agent_policy(self.model, self.spec.action_set, self.config.max_risky_fraction)
        targets = grid_targets(policy, self.config)
        gap = growth_gap(terminal_log_growth(policy, self.config, self.seeds), self.band_growth)
        row = {
            "steps": self.num_timesteps,
            "band_error": band_error(targets, self.solution),
            "near_band_error": near_band_error(targets, self.solution),
            "merton_error": merton_error(targets, self.config),
            "reversal_variation": reversal_variation(targets),
            "inaction_share": inaction_share(policy, self.solution),
            **asdict(gap),
        }
        path = self.directory / "metrics.csv"
        first = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            if first:
                writer.writeheader()
            writer.writerow(row)
        for name, value in row.items():
            if name != "steps":
                self.logger.record(f"band/{name}", value)
        self.logger.dump(self.num_timesteps)
        np.savez(
            self.directory / "policy.npz",
            steps=self.num_timesteps,
            targets=targets,
            exact_lower=self.solution.lower,
            exact_upper=self.solution.upper,
        )


def train_one(
    directory: Path,
    spec: RunSpec,
    settings: ComputeSettings,
    decisions: int,
    eval_every: int,
    device: str,
) -> float:
    """Train and evaluate one agent in ``directory / spec.name``.

    Args:
        directory: Sweep directory.
        spec: Run to train.
        settings: Compute settings shared by the sweep.
        decisions: Environment steps to train for, over all parallel environments.
        eval_every: Decisions between evaluations.
        device: Torch device for the networks.

    Returns:
        Wall time of the run, in seconds.
    """
    torch.set_num_threads(1)
    run = directory / spec.name
    run.mkdir(parents=True)
    start = time.perf_counter()
    model = build_model(spec, settings, device, run / "tensorboard")
    model.learn(decisions, callback=BandEvaluation(spec, run, eval_every))
    model.save(run / "model.zip")
    seconds = time.perf_counter() - start
    (run / "done.json").write_text(json.dumps({"seconds": seconds}) + "\n", encoding="utf-8")
    return seconds


def _train_or_record_failure(
    directory: Path,
    spec: RunSpec,
    settings: ComputeSettings,
    decisions: int,
    eval_every: int,
    device: str,
) -> str:
    """Train one run, writing the traceback to ``error.txt`` instead of raising."""
    try:
        seconds = train_one(directory, spec, settings, decisions, eval_every, device)
    except Exception:
        run = directory / spec.name
        run.mkdir(parents=True, exist_ok=True)
        (run / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        return f"{spec.name}: FAILED, see error.txt"
    return f"{spec.name}: done in {seconds:.0f} s"


def _settings(args: argparse.Namespace) -> ComputeSettings:
    return ComputeSettings(args.envs, args.batch_size, args.train_freq, args.gradient_steps)


def _write_config(directory: Path, args: argparse.Namespace, specs: list[RunSpec]) -> None:
    metadata = {
        "settings": asdict(_settings(args)),
        "decisions": args.decisions,
        "eval_every": args.eval_every,
        "device": args.device,
        "reward_scale": REWARD_SCALE,
        "qrdqn_quantiles": QUANTILES,
        "test_paths": TEST_PATHS,
        "test_seed": TEST_SEED,
        "training_environment": asdict(training_config(0.0)) | {"cost": "per run"},
        "runs": [asdict(spec) for spec in specs],
    }
    (directory / "config.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def _run(args: argparse.Namespace) -> None:
    spec = RunSpec(args.action_set, args.algorithm, args.cost, args.seed)
    args.output_dir.mkdir(parents=True)
    _write_config(args.output_dir, args, [spec])
    seconds = train_one(
        args.output_dir, spec, _settings(args), args.decisions, args.eval_every, args.device
    )
    print(f"{spec.name}: {args.decisions / seconds:.0f} decisions per second")


def _sweep(args: argparse.Namespace) -> None:
    specs = [
        RunSpec(action_set, algorithm, cost, seed)
        for action_set in args.action_sets
        for algorithm in args.algorithms
        for cost in args.costs
        for seed in args.seeds
    ]
    # QR-DQN runs take longest; starting them first keeps the pool busy until the end.
    specs.sort(key=lambda spec: spec.algorithm is not Algorithm.QRDQN)
    args.output_dir.mkdir(parents=True)
    _write_config(args.output_dir, args, specs)
    settings = _settings(args)
    # One thread per process: parallel runs, not parallel math, use the cores. Fresh
    # interpreters read these before numpy and torch start their thread pools.
    os.environ.update(dict.fromkeys(_THREAD_VARIABLES, "1"))
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(args.workers, mp_context=context) as pool:
        futures = [
            pool.submit(
                _train_or_record_failure,
                args.output_dir,
                spec,
                settings,
                args.decisions,
                args.eval_every,
                args.device,
            )
            for spec in specs
        ]
        for future in as_completed(futures):
            print(future.result(), flush=True)


def summarize(directory: Path) -> list[dict[str, float | str | int]]:
    """Return mean and standard deviation across seeds of every run's latest scores.

    Unfinished runs count with their latest checkpoint, so a group is final only when
    ``finished`` equals ``seeds`` and ``min_steps`` is the full budget; otherwise the
    group is marked provisional.

    Args:
        directory: Sweep directory with one ``metrics.csv`` per run.

    Returns:
        One row per action set, algorithm, and cost: runs with at least one score, runs
        finished, the fewest decisions among them, and the mean and spread of each score.
    """
    metadata = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    latest: dict[tuple[str, str, float], list[tuple[bool, dict[str, float]]]] = {}
    for spec in metadata["runs"]:
        run = RunSpec(
            ActionSet(spec["action_set"]), Algorithm(spec["algorithm"]), spec["cost"], spec["seed"]
        )
        metrics = directory / run.name / "metrics.csv"
        if not metrics.exists():
            continue
        with metrics.open(encoding="utf-8") as stream:
            last = list(csv.DictReader(stream))[-1]
        finished = (metrics.parent / "done.json").exists()
        key = (spec["action_set"], spec["algorithm"], spec["cost"])
        scores = {name: float(value) for name, value in last.items()}
        latest.setdefault(key, []).append((finished, scores))
    rows: list[dict[str, float | str | int]] = []
    for (action_set, algorithm, cost), runs in sorted(latest.items()):
        finished = sum(done for done, _ in runs)
        min_steps = int(min(scores["steps"] for _, scores in runs))
        row: dict[str, float | str | int] = {
            "action_set": action_set,
            "algorithm": algorithm,
            "cost": cost,
            "seeds": len(runs),
            "finished": finished,
            "min_steps": min_steps,
            "provisional": int(finished < len(runs) or min_steps < metadata["decisions"]),
        }
        for name in runs[0][1]:
            if name == "steps":
                continue
            values = np.array([scores[name] for _, scores in runs])
            row[f"{name}_mean"] = float(values.mean())
            row[f"{name}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        rows.append(row)
    return rows


def _aggregate(args: argparse.Namespace) -> None:
    rows = summarize(args.sweep_dir)
    path = args.sweep_dir / "summary.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} groups written to {path}")


def _add_training_arguments(parser: argparse.ArgumentParser) -> None:
    defaults = ComputeSettings()
    parser.add_argument("--decisions", type=int, default=500_000, help="steps per run")
    parser.add_argument("--eval-every", type=int, default=25_000, help="steps between scores")
    parser.add_argument("--envs", type=int, default=defaults.environments)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--train-freq", type=int, default=defaults.train_freq)
    parser.add_argument("--gradient-steps", type=int, default=defaults.gradient_steps)
    parser.add_argument("--device", default="cpu", help="torch device of the networks")
    parser.add_argument("--output-dir", type=Path, required=True, help="new run directory")


def main() -> None:
    """Train one agent, run the sweep, or summarize a sweep."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="train one agent")
    run.add_argument("--action-set", type=ActionSet, choices=list(ActionSet), required=True)
    run.add_argument("--algorithm", type=Algorithm, choices=list(Algorithm), required=True)
    run.add_argument("--cost", type=float, required=True, help="proportional cost per side")
    run.add_argument("--seed", type=int, required=True)
    _add_training_arguments(run)
    run.set_defaults(handler=_run)

    sweep = commands.add_parser("sweep", help="train every combination in parallel")
    sweep.add_argument("--action-sets", type=ActionSet, nargs="+", default=list(ActionSet))
    sweep.add_argument("--algorithms", type=Algorithm, nargs="+", default=list(Algorithm))
    sweep.add_argument("--costs", type=float, nargs="+", default=list(COSTS))
    sweep.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    sweep.add_argument("--workers", type=int, default=24, help="parallel processes")
    _add_training_arguments(sweep)
    sweep.set_defaults(handler=_sweep)

    aggregate = commands.add_parser("aggregate", help="summarize a sweep across seeds")
    aggregate.add_argument("--sweep-dir", type=Path, required=True)
    aggregate.set_defaults(handler=_aggregate)

    args = parser.parse_args()
    if args.command != "aggregate":
        if args.output_dir.exists():
            parser.error(f"output directory already exists: {args.output_dir}")
        if args.decisions <= 0 or args.eval_every <= 0:
            parser.error("decisions and eval-every must be positive")
    args.handler(args)


if __name__ == "__main__":
    main()
