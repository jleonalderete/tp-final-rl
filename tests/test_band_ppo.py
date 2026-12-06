from dataclasses import replace

import numpy as np
import pytest

from tp_final_rl.band_ppo import (
    PpoSettings,
    band_error,
    build_model,
    policy_targets,
    training_config,
)
from tp_final_rl.dp import solve_band
from tp_final_rl.env import MONTHLY_TEN_YEARS

COST = 0.005


def test_band_error_is_zero_only_for_the_exact_policy() -> None:
    solution = solve_band(replace(MONTHLY_TEN_YEARS, cost=COST), 801)
    config = training_config(COST, control_variate=False)
    model = build_model(config, PpoSettings(), seed=0)
    initial = policy_targets(model, config)
    np.testing.assert_allclose(initial, 0.25)
    # A constant 25% target is below the band from every state on the grid's upper part.
    assert band_error(initial, solution) > 0.1

    fractions = np.linspace(0.0, 2.0, initial.shape[1])
    steps = np.arange(0, 108, 6)
    exact = np.clip(fractions[None, :], solution.lower[steps, None], solution.upper[steps, None])
    assert band_error(exact, solution) == 0


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_training_is_reproducible_and_moves_the_policy() -> None:
    settings = PpoSettings(rollout_steps=120, batch_size=240, control_variate=True)
    config = training_config(COST, settings.control_variate)
    assert config.random_initial_fraction
    assert config.control_variate
    targets = []
    for _ in range(2):
        model = build_model(config, settings, seed=3)
        model.learn(1_920)
        targets.append(policy_targets(model, config))
    np.testing.assert_array_equal(targets[0], targets[1])
    assert not np.allclose(targets[0], 0.25)
