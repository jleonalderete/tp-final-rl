from dataclasses import replace

import numpy as np
import pytest
import torch

from tp_final_rl import band_cloning
from tp_final_rl.band_cloning import clone_band, clone_metrics, sample_states, warm_up_critic
from tp_final_rl.band_ppo import PpoSettings, build_model, policy_targets, training_config
from tp_final_rl.dp import solve_band
from tp_final_rl.env import MONTHLY_TEN_YEARS

COST = 0.005


def test_samples_are_labeled_with_the_band_policy() -> None:
    solution = solve_band(replace(MONTHLY_TEN_YEARS, cost=COST), 801)
    observations, targets = sample_states(solution, 2_000, np.random.default_rng(0))
    assert observations.shape == (2_000, 2)
    assert np.all((observations[:, 0] >= 0) & (observations[:, 0] <= 2))
    steps = np.rint(MONTHLY_TEN_YEARS.horizon * (1 - observations[:, 1])).astype(int)
    for step, fraction, target in zip(steps[:50], observations[:50, 0], targets[:50], strict=True):
        assert target == solution.policy(int(step), float(fraction))


def test_metrics_are_zero_for_the_exact_policy_and_small_near_its_edges() -> None:
    solution = solve_band(replace(MONTHLY_TEN_YEARS, cost=COST), 801)
    fractions = np.linspace(0.0, 2.0, 81)
    steps = np.arange(0, 108, 6)
    exact = np.clip(fractions[None, :], solution.lower[steps, None], solution.upper[steps, None])
    assert clone_metrics(exact, solution) == band_cloning.CloneMetrics(0.0, 0.0, 0.0)
    # Never trading is exact inside the band and misses most far from it.
    metrics = clone_metrics(np.broadcast_to(fractions, exact.shape).copy(), solution)
    assert metrics.max_error > metrics.band_error > metrics.near_edge_error > 0


def test_cloning_lowers_the_band_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(band_cloning, "_MAX_ITERATIONS", 500)
    solution = solve_band(replace(MONTHLY_TEN_YEARS, cost=COST), 801)
    config = training_config(COST, control_variate=True)
    model = build_model(config, PpoSettings(), seed=0)
    critic = [p.clone() for p in model.policy.value_net.parameters()]
    before = clone_metrics(policy_targets(model, config), solution).band_error
    assert clone_band(model, solution, seed=0) == 500
    after = clone_metrics(policy_targets(model, config), solution).band_error
    assert after < before / 3
    for old, new in zip(critic, model.policy.value_net.parameters(), strict=True):
        assert torch.equal(old, new)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_warm_up_trains_the_critic_and_leaves_the_actor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(band_cloning, "_WARMUP_CHUNK_STEPS", 1_920)
    monkeypatch.setattr(band_cloning, "_WARMUP_MAX_CHUNKS", 2)
    config = training_config(COST, control_variate=True)
    model = build_model(config, PpoSettings(rollout_steps=120, batch_size=240), seed=0)
    before = {name: p.clone() for name, p in model.policy.named_parameters()}
    assert warm_up_critic(model) == 2 * 1_920
    for name, parameter in model.policy.named_parameters():
        # Only the critic's hidden layers and output (``value_net``) may move.
        assert torch.equal(before[name], parameter) != ("value_net" in name), name
    assert all(p.requires_grad for p in model.policy.parameters())
