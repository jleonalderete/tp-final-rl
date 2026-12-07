"""Train PPO with transaction costs and score it against the exact no-trade band.

Two commands share the training code. ``hpo`` searches PPO settings with Optuna at one
cost level, minimizing the distance between the learned policy and the exact band.
``train`` runs the chosen settings over several costs and seeds.
"""

import argparse
import csv
import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import optuna
import torch
from gymnasium import Env
from gymnasium.wrappers import RescaleAction
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from torch.utils.tensorboard import SummaryWriter

from tp_final_rl.dp import BandSolution, solve_band
from tp_final_rl.env import (
    COST_LEVELS,
    MONTHLY_TEN_YEARS,
    FloatArray,
    PortfolioConfig,
    PortfolioEnv,
)

_ENVIRONMENTS = 8
_CHECKPOINTS = 5
_STUDY_NAME = "band_ppo"
# States where the learned policy is compared with the exact one.
_FRACTIONS = np.linspace(0.0, MONTHLY_TEN_YEARS.max_risky_fraction, 81)
_STEPS = np.arange(0, int(0.9 * MONTHLY_TEN_YEARS.horizon), 6)


@dataclass(frozen=True, slots=True)
class PpoSettings:
    """PPO settings searched by the study; the rest stay fixed.

    Attributes:
        learning_rate: Adam step size.
        rollout_steps: Decisions collected per environment before each update.
        batch_size: Minibatch size.
        gae_lambda: Bias-variance trade-off of the advantage estimator.
        ent_coef: Entropy bonus coefficient.
        initial_std: Initial standard deviation of the Gaussian policy, in action units
            where the full target range has length 2.
        control_variate: Train on rewards without the market shock's zero-mean term.
    """

    learning_rate: float = 3e-4
    rollout_steps: int = 240
    batch_size: int = 240
    gae_lambda: float = 0.95
    ent_coef: float = 0.0
    initial_std: float = 0.35
    control_variate: bool = False


def training_config(cost: float, control_variate: bool) -> PortfolioConfig:
    """Return the monthly ten-year market with a random initial fraction for training."""
    return replace(
        MONTHLY_TEN_YEARS,
        cost=cost,
        random_initial_fraction=True,
        control_variate=control_variate,
    )


def build_model(
    config: PortfolioConfig,
    settings: PpoSettings,
    seed: int,
    tensorboard_log: Path | None = None,
    hidden_units: int = 32,
) -> PPO:
    """Build an undiscounted PPO agent whose actions span the whole target range.

    Args:
        config: Training environment settings.
        settings: Searched PPO settings.
        seed: Seed of the networks, the policy noise, and the market.
        tensorboard_log: Directory for PPO's own training curves, if any.
        hidden_units: Width of each of the two hidden layers of the actor and the critic.

    Returns:
        A model that initially targets a 25% risky fraction from every state.
    """

    def make_env() -> Env[FloatArray, FloatArray]:
        return RescaleAction(
            PortfolioEnv(config), min_action=np.float64(-1.0), max_action=np.float64(1.0)
        )

    model = PPO(
        "MlpPolicy",
        DummyVecEnv([make_env] * _ENVIRONMENTS),
        device="cpu",
        seed=seed,
        learning_rate=settings.learning_rate,
        n_steps=settings.rollout_steps,
        batch_size=settings.batch_size,
        n_epochs=10,
        gamma=1.0,
        gae_lambda=settings.gae_lambda,
        clip_range=0.2,
        ent_coef=settings.ent_coef,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs={
            "net_arch": {"pi": [hidden_units] * 2, "vf": [hidden_units] * 2},
            "log_std_init": math.log(settings.initial_std),
        },
        tensorboard_log=str(tensorboard_log) if tensorboard_log is not None else None,
    )
    actor_head = model.policy.action_net
    assert isinstance(actor_head, torch.nn.Linear)
    assert actor_head.bias is not None
    with torch.no_grad():
        # Start away from the band so that reaching it requires learning.
        actor_head.weight.zero_()
        actor_head.bias.fill_(2 * 0.25 / config.max_risky_fraction - 1)
    return model


def policy_targets(model: PPO, config: PortfolioConfig) -> FloatArray:
    """Return the deterministic target fraction on the comparison grid.

    Args:
        model: Trained or partially trained agent.
        config: Environment settings, for the horizon and the target range.

    Returns:
        Targets with shape (steps, fractions), for ``_STEPS`` and ``_FRACTIONS``.
    """
    remaining = (config.horizon - _STEPS) / config.horizon
    observations = np.stack(
        np.broadcast_arrays(_FRACTIONS[None, :], remaining[:, None]), axis=-1
    ).reshape(-1, 2)
    actions, _ = model.predict(observations, deterministic=True)
    targets = (np.clip(actions[:, 0], -1, 1) + 1) / 2 * config.max_risky_fraction
    return targets.reshape(len(_STEPS), len(_FRACTIONS)).astype(np.float64)


def band_error(targets: FloatArray, solution: BandSolution) -> float:
    """Return the mean absolute gap between learned targets and the exact band policy."""
    exact = np.clip(_FRACTIONS[None, :], solution.lower[_STEPS, None], solution.upper[_STEPS, None])
    return float(np.abs(targets - exact).mean())


def _sample_settings(trial: optuna.Trial) -> PpoSettings:
    rollout_steps = trial.suggest_categorical("rollout_steps", [120, 240, 480, 960])
    return PpoSettings(
        learning_rate=trial.suggest_float("learning_rate", 1e-5, 3e-3, log=True),
        rollout_steps=rollout_steps,
        batch_size=trial.suggest_categorical("batch_size", [64, 240, 960]),
        gae_lambda=trial.suggest_float("gae_lambda", 0.8, 1.0),
        ent_coef=trial.suggest_float("ent_coef", 1e-8, 1e-2, log=True),
        initial_std=trial.suggest_float("initial_std", 0.05, 0.5, log=True),
        control_variate=trial.suggest_categorical("control_variate", [False, True]),
    )


def _study_worker(directory: Path, cost: float, steps: int, timeout_seconds: float) -> None:
    torch.set_num_threads(1)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.load_study(study_name=_STUDY_NAME, storage=_storage(directory))
    solution = solve_band(replace(MONTHLY_TEN_YEARS, cost=cost))

    def objective(trial: optuna.Trial) -> float:
        settings = _sample_settings(trial)
        config = training_config(cost, settings.control_variate)
        # Each trial uses its own seed so the search cannot fit one lucky seed.
        model = build_model(config, settings, seed=trial.number)
        error = math.inf
        with SummaryWriter(log_dir=str(directory / "tensorboard" / f"trial_{trial.number}")) as tb:
            for checkpoint in range(1, _CHECKPOINTS + 1):
                model.learn(steps // _CHECKPOINTS, reset_num_timesteps=False)
                error = band_error(policy_targets(model, config), solution)
                tb.add_scalar("eval/band_error", error, model.num_timesteps)
                trial.report(error, checkpoint)
                if trial.should_prune():
                    raise optuna.TrialPruned
        return error

    study.optimize(objective, timeout=timeout_seconds)


def _storage(directory: Path) -> JournalStorage:
    return JournalStorage(JournalFileBackend(str(directory / "study.log")))


def _run_study(args: argparse.Namespace) -> None:
    directory: Path = args.output_dir
    directory.mkdir(parents=True)
    optuna.create_study(
        study_name=_STUDY_NAME,
        storage=_storage(directory),
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=args.seed, constant_liar=True),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=24, n_warmup_steps=1),
    )
    arguments = {"cost": args.cost, "steps": args.steps, "workers": args.workers}
    (directory / "config.json").write_text(json.dumps(arguments, indent=2) + "\n", encoding="utf-8")
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [
            pool.submit(_study_worker, directory, args.cost, args.steps, 60 * args.timeout_minutes)
            for _ in range(args.workers)
        ]
        for future in futures:
            future.result()
    study = optuna.load_study(study_name=_STUDY_NAME, storage=_storage(directory))
    best = {"band_error": study.best_value, "settings": study.best_params}
    (directory / "best.json").write_text(json.dumps(best, indent=2) + "\n", encoding="utf-8")
    print(len(study.trials), "trials;", json.dumps(best))


def _train_one(
    directory: Path,
    cost: float,
    seed: int,
    steps: int,
    settings: PpoSettings,
    decay_learning_rate: bool,
) -> float:
    torch.set_num_threads(1)
    run = directory / f"cost_{cost:g}" / f"seed_{seed}"
    run.mkdir(parents=True)
    config = training_config(cost, settings.control_variate)
    solution = solve_band(replace(MONTHLY_TEN_YEARS, cost=cost))
    model = build_model(config, settings, seed, run / "tensorboard")
    checkpoints = 20
    error = math.inf
    with (
        SummaryWriter(log_dir=str(run / "tensorboard" / "evaluation")) as tb,
        (run / "metrics.csv").open("w", encoding="utf-8", newline="") as stream,
    ):
        writer = csv.writer(stream)
        writer.writerow(["steps", "band_error", "target_from_zero", "target_from_max"])
        for checkpoint in range(checkpoints):
            if decay_learning_rate:
                # Linear decay to zero in one step per checkpoint. SB3's own schedules
                # restart at every ``learn`` call, so the rate is set here instead.
                rate = settings.learning_rate * (1 - checkpoint / checkpoints)
                model.lr_schedule = lambda _, rate=rate: rate
            model.learn(steps // checkpoints, reset_num_timesteps=False)
            targets = policy_targets(model, config)
            error = band_error(targets, solution)
            # At the first step, the targets from both extremes estimate the band's edges.
            row = [model.num_timesteps, error, targets[0, 0], targets[0, -1]]
            writer.writerow(row)
            stream.flush()
            for name, value in zip(
                ("band_error", "lower_edge", "upper_edge"), row[1:], strict=True
            ):
                tb.add_scalar(f"eval/{name}", value, model.num_timesteps)
    np.savez(
        run / "policy.npz",
        steps=_STEPS,
        fractions=_FRACTIONS,
        targets=policy_targets(model, config),
        exact_lower=solution.lower,
        exact_upper=solution.upper,
    )
    model.save(run / "model.zip")
    return error


def _run_training(args: argparse.Namespace) -> None:
    directory: Path = args.output_dir
    settings = PpoSettings(**json.loads(args.settings.read_text(encoding="utf-8"))["settings"])
    directory.mkdir(parents=True)
    metadata = {
        "algorithm": "PPO",
        "settings": asdict(settings),
        "costs": args.costs,
        "seeds": args.seeds,
        "steps": args.steps,
        "decay_learning_rate": args.decay_learning_rate,
        "environments": _ENVIRONMENTS,
    }
    (directory / "config.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    runs = [(cost, seed) for cost in args.costs for seed in args.seeds]
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [
            pool.submit(
                _train_one, directory, cost, seed, args.steps, settings, args.decay_learning_rate
            )
            for cost, seed in runs
        ]
        for (cost, seed), future in zip(runs, futures, strict=True):
            print(f"cost {cost:g} seed {seed}: band error {future.result():.4f}")


def main() -> None:
    """Run the hyperparameter study or the final training sweep."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    study = commands.add_parser("hpo", help="search PPO settings at one cost level")
    study.add_argument("--cost", type=float, default=0.005, help="proportional cost per side")
    study.add_argument("--steps", type=int, default=500_000, help="training steps per trial")
    study.add_argument("--timeout-minutes", type=float, default=120, help="search duration")
    study.add_argument("--seed", type=int, default=20_261_205, help="seed of the sampler")
    study.set_defaults(run=_run_study)

    training = commands.add_parser("train", help="train the chosen settings over costs and seeds")
    training.add_argument("--settings", type=Path, required=True, help="best.json of a study")
    training.add_argument("--costs", type=float, nargs="+", default=list(COST_LEVELS))
    training.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    training.add_argument("--steps", type=int, default=2_000_000, help="training steps per run")
    training.add_argument(
        "--decay-learning-rate",
        action="store_true",
        help="lower the learning rate linearly to zero over the run",
    )
    training.set_defaults(run=_run_training)

    for command in (study, training):
        command.add_argument("--workers", type=int, default=24, help="parallel processes")
        command.add_argument("--output-dir", type=Path, required=True, help="new run directory")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"output directory already exists: {args.output_dir}")
    args.run(args)


if __name__ == "__main__":
    main()
