"""Train a PPO policy for the cost-free portfolio environment."""

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from gymnasium import Env
from gymnasium.wrappers import RescaleAction
from stable_baselines3 import PPO

from tp_final_rl.env import FloatArray, PortfolioConfig, PortfolioEnv

_ROLLOUT_STEPS = 1_000


def _training_env(config: PortfolioConfig) -> Env[FloatArray, FloatArray]:
    return RescaleAction(
        PortfolioEnv(config), min_action=np.float64(-1.0), max_action=np.float64(1.0)
    )


def _build_ppo(
    env: Env[FloatArray, FloatArray], seed: int, tensorboard_log: Path | None = None
) -> PPO:
    model = PPO(
        "MlpPolicy",
        env,
        device="cpu",
        seed=seed,
        learning_rate=3e-4,
        n_steps=_ROLLOUT_STEPS,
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


def main() -> None:
    """Train a fresh model for each seed and save it with its run settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    parser.add_argument("--steps", type=int, default=100_000, help="training steps per seed")
    parser.add_argument("--horizon", type=int, default=365, help="steps per episode")
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory for the run")
    args = parser.parse_args()
    seeds: list[int] = args.seeds
    steps: int = args.steps
    directory: Path = args.output_dir

    if steps <= 0 or steps % _ROLLOUT_STEPS != 0:
        parser.error(f"steps must be a positive multiple of {_ROLLOUT_STEPS}")
    if args.horizon < 1:
        parser.error("horizon must be at least 1")
    if len(seeds) != len(set(seeds)) or any(not 0 <= seed < 2**32 for seed in seeds):
        parser.error("seeds must be distinct unsigned 32-bit integers")
    if directory.exists():
        parser.error(f"output directory already exists: {directory}")

    config = PortfolioConfig(horizon=args.horizon)
    directory.mkdir(parents=True)
    metadata = {"algorithm": "PPO", "environment": asdict(config), "seeds": seeds, "steps": steps}
    (directory / "config.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    torch.set_num_threads(1)

    for seed in seeds:
        seed_directory = directory / f"seed_{seed}"
        seed_directory.mkdir()
        env = _training_env(config)
        try:
            model = _build_ppo(env, seed, seed_directory / "tensorboard")
            model.learn(total_timesteps=steps)
            model.save(seed_directory / "model.zip")
        finally:
            env.close()


if __name__ == "__main__":
    main()
