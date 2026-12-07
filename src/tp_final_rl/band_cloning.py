"""Clone the exact no-trade band into the PPO actor, then keep training it with PPO.

Two commands separate what the actor network can represent from what PPO learns.
``clone`` fits the actor's mean to the exact band policy by supervised regression, with
no reinforcement learning, for several network widths. ``continue`` starts PPO from a
cloned actor, after training only the critic, and tracks whether the band survives.
"""

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from torch.utils.tensorboard import SummaryWriter

from tp_final_rl.band_ppo import (
    _FRACTIONS,
    _STEPS,
    PpoSettings,
    band_error,
    build_model,
    policy_targets,
    training_config,
)
from tp_final_rl.dp import BandSolution, solve_band
from tp_final_rl.env import MONTHLY_TEN_YEARS, FloatArray, PortfolioConfig

# Stopping rule of the regression, fixed before any run: every ``_EVALUATE_EVERY``
# iterations the squared error on a fixed validation sample is measured, and training
# stops once it has not fallen below ``1 - _MIN_IMPROVEMENT`` times its best value for
# ``_PATIENCE`` evaluations in a row, or after ``_MAX_ITERATIONS``.
_BATCH_SIZE = 4096
_VALIDATION_SIZE = 16_384
_CLONE_LEARNING_RATE = 1e-3
_EVALUATE_EVERY = 250
_PATIENCE = 10
_MIN_IMPROVEMENT = 0.01
_MAX_ITERATIONS = 15_000
# States within this distance of a band edge, in risky fraction, count as near the kinks.
_EDGE_DISTANCE = 0.02
# Critic warm-up rule: train the critic alone in chunks, and stop once its squared error on
# the latest rollout has not fallen below ``1 - _WARMUP_MIN_IMPROVEMENT`` times its best
# value for ``_WARMUP_PATIENCE`` chunks in a row, or after ``_WARMUP_MAX_CHUNKS``.
_WARMUP_CHUNK_STEPS = 19_200
_WARMUP_PATIENCE = 3
_WARMUP_MIN_IMPROVEMENT = 0.05
_WARMUP_MAX_CHUNKS = 50
_CHECKPOINTS = 20


@dataclass(frozen=True, slots=True)
class CloneMetrics:
    """Gap between a policy's targets and the exact band policy on the comparison grid.

    Attributes:
        band_error: Mean absolute gap over the grid, in risky fraction.
        max_error: Largest absolute gap over the grid.
        near_edge_error: Mean absolute gap over states within ``_EDGE_DISTANCE`` of an edge.
    """

    band_error: float
    max_error: float
    near_edge_error: float


def sample_states(
    solution: BandSolution, size: int, rng: np.random.Generator
) -> tuple[FloatArray, FloatArray]:
    """Sample states uniformly and label them with the exact band policy.

    Args:
        solution: Exact band, which also fixes the horizon and the target range.
        size: Number of states.
        rng: Source of the fractions and steps.

    Returns:
        Observations with shape (size, 2), as the environment builds them (fraction and
        remaining time), and the exact target fractions, shape (size,).
    """
    config = solution.config
    fractions = rng.uniform(0.0, config.max_risky_fraction, size)
    steps = rng.integers(0, config.horizon, size)
    observations = np.stack([fractions, (config.horizon - steps) / config.horizon], axis=-1)
    targets = np.clip(fractions, solution.lower[steps], solution.upper[steps])
    return observations, targets


def clone_metrics(targets: FloatArray, solution: BandSolution) -> CloneMetrics:
    """Return the gap measures for targets on the comparison grid of ``policy_targets``."""
    lower = solution.lower[_STEPS, None]
    upper = solution.upper[_STEPS, None]
    gap = np.abs(targets - np.clip(_FRACTIONS[None, :], lower, upper))
    near_edge = (np.abs(_FRACTIONS[None, :] - lower) < _EDGE_DISTANCE) | (
        np.abs(_FRACTIONS[None, :] - upper) < _EDGE_DISTANCE
    )
    return CloneMetrics(
        band_error=band_error(targets, solution),
        max_error=float(gap.max()),
        near_edge_error=float(gap[near_edge].mean()),
    )


def _actor_parameters(model: PPO) -> list[torch.nn.Parameter]:
    """Return the parameters of the actor's mean: hidden layers and output layer."""
    policy = model.policy
    return [*policy.mlp_extractor.policy_net.parameters(), *policy.action_net.parameters()]


def _predicted_fraction(
    model: PPO, observations: FloatArray, config: PortfolioConfig
) -> torch.Tensor:
    """Return the actor's mean target fraction, before clipping to the target range."""
    tensor = torch.as_tensor(observations, dtype=torch.float32)
    policy = model.policy
    # The features extractor only flattens, and observations are already flat.
    mean_action = policy.action_net(policy.mlp_extractor.forward_actor(tensor))[:, 0]
    return (mean_action + 1) / 2 * config.max_risky_fraction


def clone_band(
    model: PPO, solution: BandSolution, seed: int, writer: SummaryWriter | None = None
) -> int:
    """Fit the actor's mean to the exact band policy by mean squared error.

    Every iteration draws a fresh batch from ``sample_states``. Training stops by the rule
    described at the top of this module.

    Args:
        model: Agent whose actor is trained in place; the critic and the noise are left
            untouched.
        solution: Exact band to imitate.
        seed: Seed of the sampled states.
        writer: Destination of the training and validation curves, if any.

    Returns:
        Number of iterations run.
    """
    config = solution.config
    rng = np.random.default_rng(seed)
    validation_observations, validation_targets = sample_states(solution, _VALIDATION_SIZE, rng)
    validation_tensor = torch.as_tensor(validation_targets, dtype=torch.float32)
    optimizer = torch.optim.Adam(_actor_parameters(model), lr=_CLONE_LEARNING_RATE)
    best_validation = np.inf
    evaluations_without_improvement = 0
    iteration = 0
    while iteration < _MAX_ITERATIONS and evaluations_without_improvement < _PATIENCE:
        observations, targets = sample_states(solution, _BATCH_SIZE, rng)
        prediction = _predicted_fraction(model, observations, config)
        loss = torch.mean((prediction - torch.as_tensor(targets, dtype=torch.float32)) ** 2)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        iteration += 1
        if iteration % _EVALUATE_EVERY == 0:
            with torch.no_grad():
                validation_prediction = _predicted_fraction(model, validation_observations, config)
                validation = float(torch.mean((validation_prediction - validation_tensor) ** 2))
            if validation < (1 - _MIN_IMPROVEMENT) * best_validation:
                best_validation = validation
                evaluations_without_improvement = 0
            else:
                evaluations_without_improvement += 1
            if writer is not None:
                writer.add_scalar("clone/train_mse", float(loss), iteration)
                writer.add_scalar("clone/validation_mse", validation, iteration)
                metrics = clone_metrics(policy_targets(model, config), solution)
                for name, value in asdict(metrics).items():
                    writer.add_scalar(f"eval/{name}", value, iteration)
    return iteration


def _clone_one(directory: Path, cost: float, hidden_units: int, seed: int) -> CloneMetrics:
    torch.set_num_threads(1)
    run = directory / f"cost_{cost:g}" / f"hidden_{hidden_units}" / f"seed_{seed}"
    run.mkdir(parents=True)
    solution = solve_band(replace(MONTHLY_TEN_YEARS, cost=cost))
    # Only the actor's architecture matters here; the PPO settings are irrelevant.
    model = build_model(
        training_config(cost, control_variate=True), PpoSettings(), seed, hidden_units=hidden_units
    )
    start = time.perf_counter()
    with SummaryWriter(log_dir=str(run / "tensorboard")) as writer:
        iterations = clone_band(model, solution, seed, writer)
    seconds = time.perf_counter() - start
    metrics = clone_metrics(policy_targets(model, solution.config), solution)
    summary = {"iterations": iterations, "seconds": seconds, **asdict(metrics)}
    (run / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    model.save(run / "model.zip")
    return metrics


def _run_cloning(args: argparse.Namespace) -> None:
    directory: Path = args.output_dir
    directory.mkdir(parents=True)
    metadata = {
        "costs": args.costs,
        "hidden_units": args.hidden_units,
        "seeds": args.seeds,
        "batch_size": _BATCH_SIZE,
        "validation_size": _VALIDATION_SIZE,
        "learning_rate": _CLONE_LEARNING_RATE,
        "evaluate_every": _EVALUATE_EVERY,
        "patience": _PATIENCE,
        "min_improvement": _MIN_IMPROVEMENT,
        "max_iterations": _MAX_ITERATIONS,
        "edge_distance": _EDGE_DISTANCE,
    }
    (directory / "config.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    # Widest networks first, so the slowest runs do not start last.
    widths = sorted(args.hidden_units, reverse=True)
    runs = [(c, h, s) for h in widths for c in args.costs for s in args.seeds]
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(_clone_one, directory, c, h, s) for c, h, s in runs]
        for (cost, hidden, seed), future in zip(runs, futures, strict=True):
            metrics = future.result()
            print(f"cost {cost:g} hidden {hidden} seed {seed}: {metrics}")


def _critic_error(model: PPO) -> float:
    """Return the critic's mean squared error against the returns of the latest rollout."""
    buffer = model.rollout_buffer
    observations = torch.as_tensor(buffer.observations.reshape(-1, 2), dtype=torch.float32)
    with torch.no_grad():
        values = model.policy.predict_values(observations).numpy()[:, 0]
    return float(np.mean((values - buffer.returns.reshape(-1)) ** 2))


def warm_up_critic(model: PPO, writer: SummaryWriter | None = None) -> int:
    """Train only the critic, with the actor and its noise frozen, until its error settles.

    Frozen parameters get no gradient, so PPO's optimizer leaves them unchanged. The rule
    is described at the top of this module.

    Args:
        model: Agent trained in place.
        writer: Destination of the critic's error after each chunk, if any.

    Returns:
        Environment steps used.
    """
    frozen = [*_actor_parameters(model), model.policy.log_std]
    for parameter in frozen:
        parameter.requires_grad_(False)
    best_error = np.inf
    chunks_without_improvement = 0
    chunks = 0
    while chunks < _WARMUP_MAX_CHUNKS and chunks_without_improvement < _WARMUP_PATIENCE:
        model.learn(_WARMUP_CHUNK_STEPS, reset_num_timesteps=False)
        chunks += 1
        error = _critic_error(model)
        if writer is not None:
            writer.add_scalar("warmup/critic_mse", error, model.num_timesteps)
        if error < (1 - _WARMUP_MIN_IMPROVEMENT) * best_error:
            best_error = error
            chunks_without_improvement = 0
        else:
            chunks_without_improvement += 1
    for parameter in frozen:
        parameter.requires_grad_(True)
    return model.num_timesteps


def _continue_one(
    directory: Path,
    clone_dir: Path,
    cost: float,
    seed: int,
    initial_std: float,
    steps: int,
    settings: PpoSettings,
) -> float:
    torch.set_num_threads(1)
    run = directory / f"std_{initial_std:g}" / f"seed_{seed}"
    run.mkdir(parents=True)
    config = training_config(cost, settings.control_variate)
    solution = solve_band(replace(MONTHLY_TEN_YEARS, cost=cost))
    model = build_model(
        config, replace(settings, initial_std=initial_std), seed, run / "tensorboard"
    )
    clone = PPO.load(clone_dir / f"cost_{cost:g}" / "hidden_32" / f"seed_{seed}" / "model.zip")
    policy = model.policy
    policy.mlp_extractor.policy_net.load_state_dict(
        clone.policy.mlp_extractor.policy_net.state_dict()
    )
    policy.action_net.load_state_dict(clone.policy.action_net.state_dict())
    error = band_error(policy_targets(model, config), solution)
    with (
        SummaryWriter(log_dir=str(run / "tensorboard" / "evaluation")) as tb,
        (run / "metrics.csv").open("w", encoding="utf-8", newline="") as stream,
    ):
        warmup_steps = warm_up_critic(model, tb)
        writer = csv.writer(stream)
        writer.writerow(["ppo_steps", "band_error"])
        # The first checkpoint is the cloned actor after the warm-up, before any PPO update.
        for checkpoint in range(_CHECKPOINTS):
            if checkpoint > 0:
                segments = _CHECKPOINTS - 1
                rate = settings.learning_rate * (1 - (checkpoint - 1) / segments)
                model.lr_schedule = lambda _, rate=rate: rate
                model.learn(steps // segments, reset_num_timesteps=False)
            error = band_error(policy_targets(model, config), solution)
            ppo_steps = model.num_timesteps - warmup_steps
            writer.writerow([ppo_steps, error])
            stream.flush()
            tb.add_scalar("eval/band_error", error, ppo_steps)
    (run / "warmup.json").write_text(
        json.dumps({"warmup_steps": warmup_steps}) + "\n", encoding="utf-8"
    )
    model.save(run / "model.zip")
    return error


def _run_continuation(args: argparse.Namespace) -> None:
    directory: Path = args.output_dir
    settings = PpoSettings(**json.loads(args.settings.read_text(encoding="utf-8"))["settings"])
    directory.mkdir(parents=True)
    metadata = {
        "clone_dir": str(args.clone_dir),
        "settings": asdict(settings),
        "cost": args.cost,
        "seeds": args.seeds,
        "initial_stds": args.initial_stds,
        "steps": args.steps,
        "checkpoints": _CHECKPOINTS,
        "warmup_chunk_steps": _WARMUP_CHUNK_STEPS,
        "warmup_patience": _WARMUP_PATIENCE,
        "warmup_min_improvement": _WARMUP_MIN_IMPROVEMENT,
        "warmup_max_chunks": _WARMUP_MAX_CHUNKS,
    }
    (directory / "config.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    runs = [(std, seed) for std in args.initial_stds for seed in args.seeds]
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [
            pool.submit(
                _continue_one,
                directory,
                args.clone_dir,
                args.cost,
                seed,
                std,
                args.steps,
                settings,
            )
            for std, seed in runs
        ]
        for (std, seed), future in zip(runs, futures, strict=True):
            print(f"std {std:g} seed {seed}: final band error {future.result():.4f}")


def main() -> None:
    """Run the band cloning or the PPO continuation from a cloned actor."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    cloning = commands.add_parser("clone", help="fit the actor to the exact band")
    cloning.add_argument("--costs", type=float, nargs="+", default=[0.001, 0.0025, 0.005, 0.01])
    cloning.add_argument("--hidden-units", type=int, nargs="+", default=[32, 64, 128])
    cloning.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    cloning.set_defaults(run=_run_cloning)

    continuation = commands.add_parser("continue", help="train PPO from a cloned actor")
    continuation.add_argument("--clone-dir", type=Path, required=True, help="a clone run")
    continuation.add_argument("--settings", type=Path, required=True, help="best.json of a study")
    continuation.add_argument("--cost", type=float, default=0.005, help="cost per side")
    continuation.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    continuation.add_argument("--initial-stds", type=float, nargs="+", default=[0.286, 0.05])
    continuation.add_argument("--steps", type=int, default=2_000_000, help="PPO steps per run")
    continuation.set_defaults(run=_run_continuation)

    for command in (cloning, continuation):
        command.add_argument("--workers", type=int, default=4, help="parallel processes")
        command.add_argument("--output-dir", type=Path, required=True, help="new run directory")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"output directory already exists: {args.output_dir}")
    args.run(args)


if __name__ == "__main__":
    main()
