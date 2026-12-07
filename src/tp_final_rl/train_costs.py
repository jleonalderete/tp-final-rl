"""Train and evaluate portfolio policies against the finite-horizon no-trade band."""

import argparse
import csv
import json
import math
from dataclasses import asdict, replace
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from gymnasium import Env
from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.callbacks import BaseCallback

from tp_final_rl.dp import BandSolution, solve_band
from tp_final_rl.env import MONTHLY_TEN_YEARS, FloatArray, PortfolioConfig, PortfolioEnv
from tp_final_rl.train import (
    _ROLLOUT_STEPS,
    _SAC_ENTROPY_COEFFICIENT,
    _SAC_REWARD_SCALE,
    _TD3_EXPLORATION_NOISE_PP,
    _TD3_POLICY_DELAY,
    _TD3_TARGET_NOISE_CLIP_PP,
    _TD3_TARGET_NOISE_PP,
    _build_ppo,
    _build_sac,
    _build_td3,
    _training_env,
)

_TRADE_TOLERANCE = 0.005
type Strategy = Literal["agent", "band", "hold_with_cap", "rebalance"]
type Model = PPO | SAC | TD3


def _roll_out(
    model: Model,
    config: PortfolioConfig,
    band: BandSolution,
    seeds: list[int],
    strategy: Strategy,
) -> tuple[np.ndarray, float, float]:
    environments = [PortfolioEnv(config) for _ in seeds]
    wealth = np.ones(len(seeds))
    turnover = 0.0
    fees = 0.0
    try:
        observations = np.stack(
            [env.reset(seed=seed)[0] for env, seed in zip(environments, seeds, strict=True)]
        )
        for day in range(config.horizon):
            fractions = observations[:, 0]
            if strategy == "agent":
                normalized, _ = model.predict(observations, deterministic=True)
                targets = (np.asarray(normalized, dtype=np.float64)[:, 0] + 1) * (
                    config.max_risky_fraction / 2
                )
            elif strategy == "band":
                targets = np.clip(fractions, band.lower[day], band.upper[day])
            elif strategy == "hold_with_cap":
                targets = np.minimum(fractions, config.max_risky_fraction)
            else:
                targets = np.full(len(seeds), config.merton_fraction)
            for i, (env, target) in enumerate(zip(environments, targets, strict=True)):
                obs, _, _, _, info = env.step(np.array([target]))
                observations[i] = obs
                wealth[i] = info["wealth"]
                turnover += info["turnover"]
                fees += info["cost"]
    finally:
        for env in environments:
            env.close()
    return np.log(wealth / config.initial_wealth), turnover / len(seeds), fees / len(seeds)


class _BandEvaluation(BaseCallback):
    def __init__(
        self,
        config: PortfolioConfig,
        directory: Path,
        interval: int,
        episodes: int,
        algorithm: str,
    ) -> None:
        super().__init__()
        self.config = config
        self.directory = directory
        self.interval = interval
        self.episodes = episodes
        self.algorithm = algorithm
        self.band = solve_band(config)

    def _on_step(self) -> bool:
        return True

    def _on_rollout_start(self) -> None:
        if self.num_timesteps % self.interval == 0:
            self._record("eval", self.episodes, 20261205)

    def _on_training_end(self) -> None:
        self._record("eval", self.episodes, 20261205)
        self._record("test", 512, 20261206)

    def _record(self, split: str, episodes: int, seed: int) -> None:
        assert isinstance(self.model, (PPO, SAC, TD3))
        seeds = [int(value) for value in np.random.default_rng(seed).integers(0, 2**63, episodes)]
        outcome, turnover, fees = _roll_out(self.model, self.config, self.band, seeds, "agent")
        optimal, optimal_turnover, optimal_fees = _roll_out(
            self.model, self.config, self.band, seeds, "band"
        )
        gap = 10_000 * (optimal - outcome)
        row = {
            "split": split,
            "steps": self.num_timesteps,
            "episodes": episodes,
            f"{self.algorithm}_log_growth": float(outcome.mean()),
            "band_log_growth": float(optimal.mean()),
            f"band_minus_{self.algorithm}_bp": float(gap.mean()),
            "paired_ci95_half_width_bp": float(1.96 * gap.std(ddof=1) / math.sqrt(episodes)),
            f"{self.algorithm}_turnover": turnover,
            "band_turnover": optimal_turnover,
            f"{self.algorithm}_fees": fees,
            "band_fees": optimal_fees,
            **self._record_policy_grid(split),
        }
        if split == "test":
            for strategy in ("hold_with_cap", "rebalance"):
                baseline, baseline_turnover, baseline_fees = _roll_out(
                    self.model, self.config, self.band, seeds, strategy
                )
                row[f"{strategy}_log_growth"] = float(baseline.mean())
                row[f"{strategy}_turnover"] = baseline_turnover
                row[f"{strategy}_fees"] = baseline_fees
        path = self.directory / f"{split}.csv"
        first = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            if first:
                writer.writeheader()
            writer.writerow(row)
        for name, value in row.items():
            if isinstance(value, (int, float)):
                self.logger.record(f"band/{split}_{name}", value)
        self.logger.dump(self.num_timesteps)

    def _record_policy_grid(self, split: str) -> dict[str, float]:
        x = np.linspace(0, self.config.max_risky_fraction, 401)
        if split == "test":
            path = self.directory / "policy_grid.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(
                    [
                        "step",
                        "fraction",
                        f"{self.algorithm}_target",
                        "band_target",
                        "lower",
                        "upper",
                    ]
                )
                for step in range(self.config.horizon):
                    target = self._targets(x, step)
                    lower, upper = self.band.lower[step], self.band.upper[step]
                    benchmark = np.clip(x, lower, upper)
                    writer.writerows(
                        zip(
                            [step] * len(x),
                            x,
                            target,
                            benchmark,
                            [lower] * len(x),
                            [upper] * len(x),
                            strict=True,
                        )
                    )

        metrics = {}
        for step in (0, self.config.horizon // 2, self.config.horizon - 1):
            target = self._targets(x, step)
            lower, upper = self.band.lower[step], self.band.upper[step]
            inside = (x >= lower) & (x <= upper)
            near = (x >= lower - 0.2) & (x <= upper + 0.2)
            benchmark = np.clip(x, lower, upper)
            metrics[f"step_{step}_target_mae_pp"] = float(
                100 * np.abs(target[near] - benchmark[near]).mean()
            )
            metrics[f"step_{step}_hold_inside_pct"] = float(
                100 * (np.abs(target[inside] - x[inside]) <= _TRADE_TOLERANCE).mean()
            )
        return metrics

    def _targets(self, fractions: np.ndarray, step: int) -> np.ndarray:
        time_to_go = 1 - step / self.config.horizon
        obs = np.column_stack((fractions, np.full(fractions.size, time_to_go)))
        actions, _ = self.model.predict(obs, deterministic=True)
        return (np.asarray(actions, dtype=np.float64)[:, 0] + 1) * (
            self.config.max_risky_fraction / 2
        )


def _build_model(
    algorithm: str,
    env: Env[FloatArray, FloatArray],
    seed: int,
    tensorboard_log: Path,
    config: PortfolioConfig,
) -> Model:
    if algorithm == "sac":
        return _build_sac(env, seed, tensorboard_log, hide_actor_time=False)
    if algorithm == "td3":
        return _build_td3(env, seed, tensorboard_log, max_risky_fraction=config.max_risky_fraction)
    return _build_ppo(env, seed, tensorboard_log)


def main() -> None:
    """Train a fresh policy on monthly decisions with proportional costs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cost", type=float, required=True)
    parser.add_argument("--algorithm", choices=("sac", "ppo", "td3"), default="sac")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=500_000)
    parser.add_argument("--eval-every", type=int, default=25_000)
    parser.add_argument("--eval-episodes", type=int, default=96)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.cost < 0.5:
        parser.error("cost must be nonnegative and below 0.5")
    if args.steps <= 0 or args.eval_every <= 0 or args.eval_episodes < 2:
        parser.error("steps and eval-every must be positive, and eval-episodes must be at least 2")
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be an unsigned 32-bit integer")
    if args.algorithm == "ppo" and (
        args.steps % _ROLLOUT_STEPS or args.eval_every % _ROLLOUT_STEPS
    ):
        parser.error(f"PPO steps and eval-every must be multiples of {_ROLLOUT_STEPS}")

    directory: Path = args.output_dir
    directory.mkdir(parents=True)
    torch.set_num_threads(1)
    evaluation = replace(MONTHLY_TEN_YEARS, cost=args.cost, random_initial_fraction=True)
    training = replace(evaluation, control_variate=True)
    metadata = {
        "algorithm": args.algorithm,
        "environment": asdict(training),
        "evaluation_environment": asdict(evaluation),
        "seed": args.seed,
        "steps": args.steps,
        "eval_every": args.eval_every,
        "eval_episodes": args.eval_episodes,
        "test_episodes": 512,
        "trade_tolerance": _TRADE_TOLERANCE,
        "reward_scale": 1 if args.algorithm == "ppo" else _SAC_REWARD_SCALE,
        "entropy_coefficient": _SAC_ENTROPY_COEFFICIENT if args.algorithm == "sac" else 0.0,
    }
    if args.algorithm == "ppo":
        metadata["rollout_steps"] = _ROLLOUT_STEPS
    if args.algorithm == "td3":
        metadata["exploration_noise_std_pp"] = _TD3_EXPLORATION_NOISE_PP
        metadata["target_noise_std_pp"] = _TD3_TARGET_NOISE_PP
        metadata["target_noise_clip_pp"] = _TD3_TARGET_NOISE_CLIP_PP
        metadata["policy_delay"] = _TD3_POLICY_DELAY
    (directory / "config.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    env = _training_env(training)
    try:
        log_dir = directory / "tensorboard"
        model = _build_model(args.algorithm, env, args.seed, log_dir, training)
        callback = _BandEvaluation(
            evaluation, directory, args.eval_every, args.eval_episodes, args.algorithm
        )
        model.learn(total_timesteps=args.steps, callback=callback)
        model.save(directory / "model.zip")
    finally:
        env.close()


if __name__ == "__main__":
    main()
