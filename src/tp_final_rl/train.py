"""Train PPO or SAC for the cost-free portfolio environment."""

import argparse
import csv
import json
import math
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from gymnasium import Env, Wrapper
from gymnasium.wrappers import RescaleAction, TransformReward
from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.noise import ActionNoise
from torch.utils.tensorboard import SummaryWriter

from tp_final_rl.diagnostics import PairedUpdates
from tp_final_rl.env import FloatArray, PortfolioConfig, PortfolioEnv
from tp_final_rl.evaluate import _daily_reference, _merton_fraction, _summarize
from tp_final_rl.policies import FractionOnlyActorPolicy, FractionOnlySACPolicy

_ROLLOUT_STEPS = 1_000
_EVALUATION_SEED = 20_261_202
_TEST_SEED = 20_261_203
_SAC_REWARD_SCALE = 1_000
_SAC_ENTROPY_COEFFICIENT = 0.001
_INITIAL_TARGET_PP = 50
# TD3 noise in percentage points of risky fraction, converted to action units when building.
_TD3_EXPLORATION_NOISE_PP = 10
_TD3_TARGET_NOISE_PP = 2
_TD3_TARGET_NOISE_CLIP_PP = 5
_TD3_POLICY_DELAY = 2


type RewardMode = Literal["single", "antithetic", "independent"]


class _TwoShockReward(Wrapper[FloatArray, FloatArray, FloatArray, FloatArray]):
    """Average two daily log returns while the first shock drives the portfolio."""

    def __init__(self, env: PortfolioEnv, mode: RewardMode) -> None:
        if mode not in ("antithetic", "independent"):
            raise ValueError("Two-shock rewards require a paired mode")
        super().__init__(env)
        self.mode = mode
        self.log_drift = (env.config.mu - env.config.sigma**2 / 2) * env.config.dt
        self.log_vol = env.config.sigma * math.sqrt(env.config.dt)
        self.second_rng = np.random.default_rng()

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[FloatArray, dict[str, Any]]:
        """Seed the independent second stream alongside the primary market."""
        if seed is not None:
            self.second_rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))
        return super().reset(seed=seed, options=options)

    def step(self, action: FloatArray) -> tuple[FloatArray, float, bool, bool, dict[str, Any]]:
        """Keep the observed path and average the two log rewards for PPO."""
        obs, reward, terminated, truncated, info = self.env.step(action)
        if self.mode == "antithetic":
            second_log = 2 * self.log_drift - math.log(info["risky_growth"])
        else:
            second_log = self.log_drift + self.log_vol * self.second_rng.standard_normal()
        target = info["target_fraction"]
        second_reward = math.log(target * math.exp(second_log) + (1 - target) * info["safe_growth"])
        return obs, (float(reward) + second_reward) / 2, terminated, truncated, info


def _training_env(
    config: PortfolioConfig, reward_mode: RewardMode = "single"
) -> Env[FloatArray, FloatArray]:
    env = PortfolioEnv(config)
    return RescaleAction(
        env if reward_mode == "single" else _TwoShockReward(env, reward_mode),
        min_action=np.float64(-1.0),
        max_action=np.float64(1.0),
    )


def _build_ppo(
    env: Env[FloatArray, FloatArray],
    seed: int,
    tensorboard_log: Path | None = None,
    *,
    rollout_steps: int = _ROLLOUT_STEPS,
    hide_actor_time: bool = False,
) -> PPO:
    model = PPO(
        FractionOnlyActorPolicy if hide_actor_time else "MlpPolicy",
        env,
        device="cpu",
        seed=seed,
        learning_rate=3e-4,
        n_steps=rollout_steps,
        batch_size=100,
        n_epochs=10,
        gamma=1.0,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs={
            "net_arch": {"pi": [32, 32], "vf": [32, 32]},
            "log_std_init": math.log(0.35),
        },
        tensorboard_log=str(tensorboard_log) if tensorboard_log is not None else None,
    )
    actor_head = model.policy.action_net
    assert isinstance(actor_head, torch.nn.Linear)
    assert actor_head.bias is not None
    with torch.no_grad():
        # Start at a 25% allocation so reaching Merton's 50% requires learning.
        actor_head.weight.zero_()
        actor_head.bias.fill_(-0.5)
    return model


def _build_sac(
    env: Env[FloatArray, FloatArray],
    seed: int,
    tensorboard_log: Path,
    *,
    hide_actor_time: bool,
) -> SAC:
    model = SAC(
        FractionOnlySACPolicy if hide_actor_time else "MlpPolicy",
        TransformReward(env, lambda reward: float(reward) * _SAC_REWARD_SCALE),
        device="cpu",
        seed=seed,
        gamma=1.0,
        ent_coef=_SAC_ENTROPY_COEFFICIENT,
        learning_starts=1_000,
        batch_size=100,
        policy_kwargs={"net_arch": [32, 32]},
        tensorboard_log=str(tensorboard_log),
    )
    mean = model.actor.mu
    log_std = model.actor.log_std
    assert isinstance(mean, torch.nn.Linear)
    assert isinstance(log_std, torch.nn.Linear)
    with torch.no_grad():
        mean.weight.zero_()
        mean.bias.fill_(math.atanh(-0.5))
        log_std.weight.zero_()
        log_std.bias.fill_(math.log(0.35))
    return model


class _GaussianActionNoise(ActionNoise):
    """Independent zero-mean Gaussian exploration noise from a seeded generator."""

    def __init__(self, std: float, rng: np.random.Generator) -> None:
        super().__init__()
        self.std = std
        self.rng = rng

    def __call__(self) -> FloatArray:
        """Draw one noise vector for the single action dimension."""
        return self.rng.normal(0.0, self.std, size=1)


def _fraction_points_to_action(points: float, max_risky_fraction: float) -> float:
    """Convert a distance in risky-fraction points to normalized action units.

    ``RescaleAction`` maps the action range ``[-1, 1]`` linearly onto target fractions
    ``[0, max_risky_fraction]``, so one action unit spans ``max_risky_fraction / 2``.

    Args:
        points: Distance in percentage points of risky fraction (10 means 0.10).
        max_risky_fraction: Largest target fraction of the environment.

    Returns:
        The same distance in normalized action units.
    """
    return points / 100 / (max_risky_fraction / 2)


def _build_td3(
    env: Env[FloatArray, FloatArray],
    seed: int,
    tensorboard_log: Path,
    *,
    max_risky_fraction: float,
) -> TD3:
    """Build TD3 with SAC's shared settings and noise fixed in risky-fraction points.

    Exploration adds Gaussian noise with a 10-point standard deviation to the
    deterministic target. Target smoothing uses 2 points clipped at 5, well below the
    library default of 0.2 action units, which at 200% leverage is 20 points and wider
    than the no-trade bands under study.

    Args:
        env: Training environment with actions normalized to ``[-1, 1]``.
        seed: Seed for the networks, the replay sampling, and the exploration noise.
        tensorboard_log: Directory for the training curves.
        max_risky_fraction: Largest target fraction, used to convert noise to action units.

    Returns:
        A TD3 model whose deterministic actor targets 50% risky in every state.
    """
    action_noise = _GaussianActionNoise(
        _fraction_points_to_action(_TD3_EXPLORATION_NOISE_PP, max_risky_fraction),
        np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(2,))),
    )
    model = TD3(
        "MlpPolicy",
        TransformReward(env, lambda reward: float(reward) * _SAC_REWARD_SCALE),
        device="cpu",
        seed=seed,
        learning_rate=3e-4,
        gamma=1.0,
        learning_starts=1_000,
        batch_size=100,
        action_noise=action_noise,
        policy_delay=_TD3_POLICY_DELAY,
        target_policy_noise=_fraction_points_to_action(_TD3_TARGET_NOISE_PP, max_risky_fraction),
        target_noise_clip=_fraction_points_to_action(_TD3_TARGET_NOISE_CLIP_PP, max_risky_fraction),
        policy_kwargs={"net_arch": [32, 32]},
        tensorboard_log=str(tensorboard_log),
    )
    output = model.actor.mu[-2]
    assert isinstance(output, torch.nn.Linear)
    assert output.bias is not None
    initial_action = _fraction_points_to_action(_INITIAL_TARGET_PP, max_risky_fraction) - 1
    with torch.no_grad():
        # The output layer feeds a tanh, so a constant pre-activation gives a constant target.
        output.weight.zero_()
        output.bias.fill_(math.atanh(initial_action))
    # TD3 copies the actor into its target network at construction; copy the new start too.
    model.actor_target.load_state_dict(model.actor.state_dict())
    return model


def _evaluate_policy(
    predict: Callable[[FloatArray], FloatArray], config: PortfolioConfig, episodes: int, seed: int
) -> dict[str, float]:
    market_seed, random_seed = np.random.SeedSequence(seed).spawn(2)
    seeds = np.random.default_rng(market_seed).integers(0, 2**63, size=episodes)
    environments = [_training_env(config) for _ in range(episodes)]
    targets = np.empty((config.horizon, episodes))
    risky_growth = np.empty_like(targets)
    safe_growth = np.empty_like(targets)
    returns = np.zeros(episodes)

    try:
        observations = np.stack(
            [
                env.reset(seed=int(path_seed))[0]
                for env, path_seed in zip(environments, seeds, strict=True)
            ]
        )
        for day in range(config.horizon):
            actions = predict(observations)
            for episode, env in enumerate(environments):
                observations[episode], reward, _, _, info = env.step(actions[episode])
                returns[episode] += reward
                targets[day, episode] = info["target_fraction"]
                risky_growth[day, episode] = info["risky_growth"]
                safe_growth[day, episode] = info["safe_growth"]
    finally:
        for env in environments:
            env.close()

    merton = _merton_fraction(config)
    merton_returns = np.log(merton * risky_growth + (1 - merton) * safe_growth).sum(axis=0)
    stats = _summarize(np.column_stack((merton_returns, returns)), merton_index=0)
    # Next-day shocks are independent of the action at the start of that day.
    _, expected = _daily_reference(config, np.concatenate(([merton], targets.ravel())), merton)
    random_targets = np.random.default_rng(random_seed).random(targets.shape)
    random_growth = random_targets * risky_growth + (1 - random_targets) * safe_growth

    return {
        "mean_risky_fraction_pct": 100 * float(targets.mean()),
        "merton_fraction_pct": 100 * merton,
        "action_mae_pp": 100 * float(np.abs(targets - merton).mean()),
        "expected_shortfall_bp": 10_000 * float(expected[0] - expected[1:].mean()),
        "paired_gap_bp": 10_000 * float(stats.gap[1]),
        "paired_ci95_half_width_bp": 10_000 * float(stats.gap_margin[1]),
        "policy_log_growth_pct": 100 * float(stats.mean[1]),
        "merton_log_growth_pct": 100 * float(stats.mean[0]),
        "cash_log_growth_pct": 100 * float(np.log(safe_growth).sum(axis=0).mean()),
        "all_risky_log_growth_pct": 100 * float(np.log(risky_growth).sum(axis=0).mean()),
        "random_log_growth_pct": 100 * float(np.log(random_growth).sum(axis=0).mean()),
    }


class _CheckpointEvaluation(BaseCallback):
    def __init__(
        self,
        config: PortfolioConfig,
        directory: Path,
        writer: SummaryWriter,
        interval: int,
        eval_episodes: int,
        test_episodes: int,
    ) -> None:
        super().__init__()
        self.config = config
        self.csv_path = directory / "metrics.csv"
        self.markdown_path = directory / "checkpoints.md"
        self.writer = writer
        self.interval = interval
        self.eval_episodes = eval_episodes
        self.test_episodes = test_episodes

    def _on_training_start(self) -> None:
        self.markdown_path.write_text(
            "# PPO checkpoint evaluation\n\n"
            "Log-growth gaps are per episode. Positive gaps favor Merton.\n\n"
            "| Split | Steps | Risky target (%) | Merton (%) | Action MAE (pp) | "
            "Expected shortfall (bp) | Paired gap (bp) | Paired 95% CI (bp) |\n"
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |\n",
            encoding="utf-8",
        )
        self._record("eval", self.eval_episodes, _EVALUATION_SEED)

    def _on_rollout_start(self) -> None:
        # SB3 starts the next rollout after applying the previous gradient updates.
        if self.num_timesteps and self.num_timesteps % self.interval == 0:
            self._record("eval", self.eval_episodes, _EVALUATION_SEED)

    def _on_step(self) -> bool:
        return True

    def _on_training_end(self) -> None:
        self._record("eval", self.eval_episodes, _EVALUATION_SEED)
        self._record("test", self.test_episodes, _TEST_SEED)

    def _predict(self, observations: FloatArray) -> FloatArray:
        actions, _ = self.model.predict(observations, deterministic=True)
        return np.asarray(actions, dtype=np.float64)

    def _record(self, split: str, episodes: int, seed: int) -> None:
        metrics = _evaluate_policy(self._predict, self.config, episodes, seed)
        if isinstance(self.model, SAC):
            observation = np.array([[self.config.initial_risky_fraction, 1.0]])
            tensor, _ = self.model.policy.obs_to_tensor(observation)
            with torch.no_grad():
                _, log_std, _ = self.model.actor.get_action_dist_params(tensor)
            metrics["reset_pre_tanh_action_std"] = float(log_std.exp().item())
        row = {
            "split": split,
            "steps": self.num_timesteps,
            "episodes": episodes,
            "seed": seed,
            **metrics,
        }
        write_header = not self.csv_path.exists()
        with self.csv_path.open("a", encoding="utf-8", newline="") as stream:
            csv_writer = csv.DictWriter(stream, fieldnames=list(row))
            if write_header:
                csv_writer.writeheader()
            csv_writer.writerow(row)

        gap = metrics["paired_gap_bp"]
        margin = metrics["paired_ci95_half_width_bp"]
        with self.markdown_path.open("a", encoding="utf-8") as stream:
            stream.write(
                f"| {split} | {self.num_timesteps} | {metrics['mean_risky_fraction_pct']:.2f} | "
                f"{metrics['merton_fraction_pct']:.2f} | {metrics['action_mae_pp']:.2f} | "
                f"{metrics['expected_shortfall_bp']:.2f} | {gap:.2f} | "
                f"[{gap - margin:.2f}, {gap + margin:.2f}] |\n"
            )
        for name, value in metrics.items():
            self.writer.add_scalar(f"{split}/{name}", value, self.num_timesteps)
        self.writer.flush()


def main() -> None:
    """Train a fresh model for each seed and save it with its run settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=("ppo", "sac"), default="ppo")
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    parser.add_argument("--steps", type=int, default=100_000, help="training steps per seed")
    parser.add_argument(
        "--rollout-steps", type=int, default=_ROLLOUT_STEPS, help="steps collected before an update"
    )
    parser.add_argument("--horizon", type=int, default=365, help="steps per episode")
    market_defaults = PortfolioConfig()
    parser.add_argument("--mu", type=float, default=market_defaults.mu, help="annual risky drift")
    parser.add_argument(
        "--sigma", type=float, default=market_defaults.sigma, help="annualized risky volatility"
    )
    parser.add_argument(
        "--hide-actor-time",
        action="store_true",
        help="hide remaining time from the actor while keeping it available to the critic",
    )
    parser.add_argument(
        "--reward-mode",
        choices=("single", "antithetic", "independent"),
        default="single",
        help="market shocks used per training decision; evaluation always uses one shock",
    )
    parser.add_argument(
        "--diagnose-updates",
        action="store_true",
        help="compare realized and expected reward updates on each one-day rollout",
    )
    parser.add_argument("--eval-every", type=int, default=10_000, help="steps between evaluations")
    parser.add_argument("--eval-episodes", type=int, default=128, help="paths for each checkpoint")
    parser.add_argument(
        "--test-episodes", type=int, default=1_024, help="held-out paths for the final test"
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory for the run")
    args = parser.parse_args()
    seeds: list[int] = args.seeds
    steps: int = args.steps
    rollout_steps: int = args.rollout_steps
    directory: Path = args.output_dir

    if args.algorithm == "ppo" and rollout_steps < 2:
        parser.error("rollout-steps must be at least 2")
    if args.algorithm == "ppo" and (steps <= 0 or steps % rollout_steps != 0):
        parser.error("steps must be a positive multiple of rollout-steps")
    if args.algorithm == "ppo" and (args.eval_every <= 0 or args.eval_every % rollout_steps != 0):
        parser.error("eval-every must be a positive multiple of rollout-steps")
    if steps <= 0 or args.eval_every <= 0:
        parser.error("steps and eval-every must be positive")
    if args.eval_episodes < 2 or args.test_episodes < 2:
        parser.error("eval-episodes and test-episodes must be at least 2")
    if args.horizon < 1:
        parser.error("horizon must be at least 1")
    if args.diagnose_updates and args.horizon != 1:
        parser.error("--diagnose-updates requires --horizon 1")
    if args.diagnose_updates and args.algorithm != "ppo":
        parser.error("--diagnose-updates requires PPO")
    if len(seeds) != len(set(seeds)) or any(not 0 <= seed < 2**32 for seed in seeds):
        parser.error("seeds must be distinct unsigned 32-bit integers")
    if directory.exists():
        parser.error(f"output directory already exists: {directory}")

    if args.sigma == 0:
        parser.error("--sigma must be positive for the Merton benchmark")
    try:
        config = PortfolioConfig(horizon=args.horizon, mu=args.mu, sigma=args.sigma)
    except ValueError as error:
        parser.error(str(error))
    directory.mkdir(parents=True)
    metadata = {
        "algorithm": args.algorithm.upper(),
        "environment": asdict(config),
        "seeds": seeds,
        "steps": steps,
        "eval_every": args.eval_every,
        "eval_episodes": args.eval_episodes,
        "eval_seed": _EVALUATION_SEED,
        "test_episodes": args.test_episodes,
        "test_seed": _TEST_SEED,
    }
    if args.diagnose_updates:
        metadata["diagnose_updates"] = True
    if args.algorithm == "sac":
        metadata["reward_scale"] = _SAC_REWARD_SCALE
        metadata["entropy_coefficient"] = _SAC_ENTROPY_COEFFICIENT
    else:
        metadata["rollout_steps"] = rollout_steps
    if args.hide_actor_time:
        metadata["actor_inputs"] = ["risky_fraction"]
        metadata["critic_inputs"] = ["risky_fraction", "remaining_time"]
    if args.reward_mode != "single":
        metadata["training_reward_mode"] = args.reward_mode
        metadata["evaluation_reward_mode"] = "single"
    (directory / "config.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    torch.set_num_threads(1)

    for seed in seeds:
        seed_directory = directory / f"seed_{seed}"
        seed_directory.mkdir()
        env = _training_env(config, args.reward_mode)
        try:
            tensorboard_dir = seed_directory / "tensorboard"
            model = (
                _build_sac(env, seed, tensorboard_dir, hide_actor_time=args.hide_actor_time)
                if args.algorithm == "sac"
                else _build_ppo(
                    env,
                    seed,
                    tensorboard_dir,
                    rollout_steps=rollout_steps,
                    hide_actor_time=args.hide_actor_time,
                )
            )
            with SummaryWriter(log_dir=str(tensorboard_dir / "evaluation")) as writer:
                checkpoint_eval = _CheckpointEvaluation(
                    config,
                    seed_directory,
                    writer,
                    args.eval_every,
                    args.eval_episodes,
                    args.test_episodes,
                )
                callbacks: list[BaseCallback] = [checkpoint_eval]
                if args.diagnose_updates:
                    callbacks.append(PairedUpdates(config, seed_directory))
                model.learn(total_timesteps=steps, callback=callbacks)
            model.save(seed_directory / "model.zip")
        finally:
            env.close()


if __name__ == "__main__":
    main()
