"""Compare individual PPO updates on realized and mean one-day rewards."""

import csv
from copy import copy, deepcopy
from pathlib import Path

import numpy as np
import torch
from matplotlib.figure import Figure
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import Logger

from tp_final_rl.env import FloatArray, PortfolioConfig
from tp_final_rl.evaluate import _daily_reference, _merton_fraction


def _policy_location(model: PPO, observation: FloatArray) -> tuple[float, float, float]:
    with torch.no_grad():
        obs, _ = model.policy.obs_to_tensor(observation)
        gaussian = model.policy.get_distribution(obs)
        mean = float(gaussian.mode().item())
        std = float(model.policy.log_std.exp().item())
    return mean, std, 50 * (float(np.clip(mean, -1, 1)) + 1)


def _expected_rewards(config: PortfolioConfig, raw_actions: FloatArray) -> FloatArray:
    # Preserve the raw Gaussian action for the PPO likelihood. The environment
    # pays only on the fraction actually executed by its [-1, 1] wrapper.
    targets = (np.clip(raw_actions.astype(np.float64), -1, 1) + 1) / 2
    return _daily_reference(config, targets.ravel(), _merton_fraction(config))[1]


def _shadow_update(model: PPO, rewards: FloatArray) -> PPO:
    # PPO.train only needs the policy (including Adam), buffer, schedules and logger.
    # The shadow never steps or resets the shared training environment.
    shadow = copy(model)
    shadow.policy = deepcopy(model.policy)
    buffer = shadow.rollout_buffer = deepcopy(model.rollout_buffer)
    shadow.set_logger(Logger(None, []))
    shadow._update_current_progress_remaining(model.num_timesteps, model._total_timesteps)
    buffer.rewards[:] = rewards.reshape(buffer.rewards.shape)
    # All transitions are terminal. Use SB3's own arithmetic for both targets.
    buffer.compute_returns_and_advantage(torch.zeros(buffer.n_envs), np.ones(buffer.n_envs))

    # SB3 draws each epoch's minibatch permutation from NumPy's global RNG.
    numpy_state = np.random.get_state()  # noqa: NPY002
    try:
        with torch.random.fork_rng(devices=[]):
            shadow.train()
    finally:
        np.random.set_state(numpy_state)  # noqa: NPY002
    return shadow


class PairedUpdates(BaseCallback):
    """Record one counterfactual update per rollout of the one-day CPU experiment."""

    def __init__(self, config: PortfolioConfig, directory: Path) -> None:
        super().__init__()
        if config.horizon != 1:
            raise ValueError("Paired updates require a one-step episode")
        self.config = config
        self.directory = directory
        self.observation = np.array([config.initial_risky_fraction, 1.0])
        self.pending: dict[str, float] = {}

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        assert isinstance(self.model, PPO)
        actions = self.model.rollout_buffer.actions
        mean, std, target = _policy_location(self.model, self.observation)
        shadow = _shadow_update(self.model, _expected_rewards(self.config, actions))
        expected_mean, _, expected_target = _policy_location(shadow, self.observation)
        self.pending = {
            "steps": self.num_timesteps,
            "raw_mean": mean,
            "raw_std": std,
            "target_pct": target,
            "lower_clip_pct": 100 * float(np.mean(actions < -1)),
            "upper_clip_pct": 100 * float(np.mean(actions > 1)),
            "expected_raw_mean_delta": expected_mean - mean,
            "expected_target_delta_pp": expected_target - target,
        }

    def _record_observed(self) -> None:
        if not self.pending:
            return
        assert isinstance(self.model, PPO)
        mean, _, target = _policy_location(self.model, self.observation)
        row = self.pending
        row["observed_raw_mean_delta"] = mean - row["raw_mean"]
        row["observed_target_delta_pp"] = target - row["target_pct"]
        path = self.directory / "updates.csv"
        first = not path.exists()
        with path.open("a", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            if first:
                writer.writeheader()
            writer.writerow(row)
        self.pending = {}

    def _on_rollout_start(self) -> None:
        self._record_observed()

    def _on_training_end(self) -> None:
        self._record_observed()
        _summarize_updates(self.directory, 100 * _merton_fraction(self.config))


def _summarize_updates(directory: Path, reference_pct: float) -> None:
    data = np.genfromtxt(directory / "updates.csv", delimiter=",", names=True, ndmin=1)
    steps = data["steps"]
    before = data["target_pct"]
    observed = data["observed_target_delta_pp"]
    expected = data["expected_target_delta_pp"]
    error = np.abs(before - reference_pct)
    observed_gain = error - np.abs(before + observed - reference_pct)
    expected_gain = error - np.abs(before + expected - reference_pct)
    rows = []
    for start, stop in ((0, 100_000), (100_000, 230_000), (230_000, int(steps[-1]))):
        mask = (start < steps) & (steps <= stop)
        if np.any(mask):
            rows.append(
                {
                    "start_exclusive": start,
                    "end_inclusive": int(steps[mask][-1]),
                    "rollouts": int(mask.sum()),
                    "observed_away_expected_toward": int(
                        ((observed_gain < 0) & (expected_gain > 0) & mask).sum()
                    ),
                    "observed_toward_expected_away": int(
                        ((observed_gain > 0) & (expected_gain < 0) & mask).sum()
                    ),
                    "mean_observed_error_reduction_pp": float(observed_gain[mask].mean()),
                    "mean_expected_error_reduction_pp": float(expected_gain[mask].mean()),
                    "mean_lower_clip_pct": float(data["lower_clip_pct"][mask].mean()),
                    "mean_upper_clip_pct": float(data["upper_clip_pct"][mask].mean()),
                }
            )
    with (directory / "update_periods.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    figure = Figure(figsize=(8, 7), layout="constrained")
    allocation, clipping, change = figure.subplots(3, sharex=True)
    allocation.plot(steps, before + observed, label="Observed training policy")
    allocation.axhline(reference_pct, color="black", linestyle=":", label="Optimal allocation")
    allocation.set_ylabel("Risky target (%)")
    allocation.legend()
    clipping.plot(steps, data["lower_clip_pct"], label="Clipped to cash")
    clipping.plot(steps, data["upper_clip_pct"], label="Clipped to all risky", linestyle="--")
    clipping.set_ylabel("Rollout actions (%)")
    clipping.legend()
    change.axhline(0, color="black", linewidth=0.7)
    change.plot(steps, expected_gain - observed_gain, linewidth=0.8)
    change.set_ylabel("Extra error reduction\nwith mean rewards (pp)")
    change.set_xlabel("Training steps")
    for axis in (allocation, clipping, change):
        for boundary in (100_000, 230_000):
            if boundary < steps[-1]:
                axis.axvline(boundary, linestyle=":", color="gray", linewidth=0.8)
    figure.suptitle(f"Paired one-day PPO updates | {directory.name.replace('_', ' ')}")
    figure.savefig(directory / "paired_updates.pdf")
