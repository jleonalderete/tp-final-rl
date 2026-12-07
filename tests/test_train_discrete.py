import csv
import json
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
from gymnasium.spaces import Discrete

from tp_final_rl.discrete_actions import ActionSet
from tp_final_rl.train_discrete import (
    Algorithm,
    ComputeSettings,
    RunSpec,
    build_model,
    summarize,
    train_one,
)


@pytest.mark.parametrize("algorithm", list(Algorithm))
def test_model_is_undiscounted_with_small_networks(algorithm: Algorithm) -> None:
    spec = RunSpec(ActionSet.RELATIVE, algorithm, 0.001, 0)
    model = build_model(spec, ComputeSettings(), "cpu", None)
    assert model.gamma == 1
    assert isinstance(model.action_space, Discrete)
    assert model.action_space.n == 11
    layers = [layer for layer in model.policy.modules() if isinstance(layer, torch.nn.Linear)]
    widths = [layer.out_features for layer in layers]
    assert widths[:2] == [32, 32]


def test_runs_record_scores_and_are_summarized(tmp_path: Path) -> None:
    specs = [RunSpec(ActionSet.TARGET, Algorithm.DQN, 0.005, seed) for seed in (1, 2)]
    runs = {"decisions": 300, "runs": [asdict(spec) for spec in specs]}
    (tmp_path / "config.json").write_text(json.dumps(runs), encoding="utf-8")
    for spec in specs:
        train_one(tmp_path, spec, ComputeSettings(), decisions=300, eval_every=200, device="cpu")
    with (tmp_path / specs[0].name / "metrics.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    # One score at 200 decisions and one at the end.
    assert [int(row["steps"]) for row in rows] == [200, 300]
    assert 0 <= float(rows[-1]["inaction_share"]) <= 1

    (summary,) = summarize(tmp_path)
    assert summary["seeds"] == summary["finished"] == 2
    assert summary["min_steps"] == 300
    assert summary["provisional"] == 0
    assert summary["action_set"] == "target"
    assert "band_error_mean" in summary
    assert "gap_bp_std" in summary


def test_unfinished_runs_are_summarized_as_provisional(tmp_path: Path) -> None:
    spec = RunSpec(ActionSet.RELATIVE, Algorithm.DQN, 0.0, 1)
    runs = {"decisions": 300, "runs": [asdict(spec)]}
    (tmp_path / "config.json").write_text(json.dumps(runs), encoding="utf-8")
    train_one(tmp_path, spec, ComputeSettings(), decisions=200, eval_every=200, device="cpu")
    (tmp_path / spec.name / "done.json").unlink()

    (summary,) = summarize(tmp_path)
    assert summary["finished"] == 0
    assert summary["min_steps"] == 200
    assert summary["provisional"] == 1
