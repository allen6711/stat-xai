"""Boundary cases found during the statistical audit."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from statxai.attribution import binary_loss, linear_shapley
from statxai.bootstrap import evaluate
from statxai.cli import main
from statxai.datasets import wdbc
from statxai.io import load_config, save_json
from statxai.metrics import compare_rankings, feature_summaries, prediction_metrics, top_k
from statxai.models import fit_model, positive_probability

CONFIGS = Path(__file__).parents[1] / "configs"


def test_losses_and_prediction_metrics_require_binary_cases():
    for labels, p in [
        ([[0], [1]], [0.1, 0.8]),
        ([1, 2], [0.2, 0.6]),
        ([0, 1], [0.4, np.inf]),
        ([0, 1], [0.2, -0.1]),
    ]:
        for function in (binary_loss, prediction_metrics):
            with pytest.raises(ValueError):
                function(labels, p)
    np.testing.assert_allclose(binary_loss([0, 1], 0.5), np.log(2))


def test_invalid_estimator_outputs():
    class Estimator:
        def predict_proba(self, x):
            return self.outputs

    model = Estimator()
    for outputs in (
        [[0.2, 0.8]],
        [[0.2], [0.3]],
        [[0.2, np.nan], [0.1, 0.9]],
        [[0.2, 0.8], [-0.2, 1.2]],
    ):
        model.outputs = np.array(outputs)
        with pytest.raises(ValueError, match="probabilities"):
            positive_probability(model, np.ones((2, 1)))


def test_reject_misaligned_or_nonfinite_input():
    data = wdbc(42, 0.25)
    config = load_config(CONFIGS / "pilot.yaml")
    with pytest.raises(ValueError, match="disjoint"):
        evaluate(replace(data, eval_indices=data.train_indices[:143]), config)
    with pytest.raises(ValueError, match="aligned"):
        evaluate(replace(data, feature_names=data.feature_names[:-1]), config)
    with pytest.raises(ValueError, match="finite"):
        fit_model(
            "forest", np.array([[1.0], [np.nan]]), np.array([0, 1]), {"n_estimators": 1}, 42
        )
    with pytest.raises(ValueError, match="aligned"):
        linear_shapley(data.x_eval, np.ones(1), 0.0, np.ones(1))
    with pytest.raises(ValueError, match="aligned"):
        feature_summaries(["a"], [1, 2], [[2, 3]], [1])


def test_signed_reverse_rankings_and_top_five_overlap():
    values = np.arange(-9, 0)
    opposite = compare_rankings(values, values[::-1], [5])
    assert opposite["spearman"] == opposite["kendall"] == -1
    assert opposite["jaccard_5"] == 1 / 9
    assert compare_rankings(values, values, [5])["jaccard_5"] == 1
    for k in [True, 1.5]:
        with pytest.raises(ValueError):
            top_k(values, k)
    for other in ([], values[:-1], values[:, None]):
        with pytest.raises(ValueError):
            compare_rankings(values, other, [5])


def test_duplicate_yaml_and_incompatible_commands(tmp_path, capsys):
    config = tmp_path / "duplicate.yaml"
    config.write_text((CONFIGS / "pilot.yaml").read_text() + "\nrefits: 5\n")
    with pytest.raises(ValueError, match="Duplicate"):
        load_config(config)
    for command, name in [
        ("pilot", "attribution"),
        ("methods", "biomedical"),
        ("biomedical", "pilot"),
        ("simulation", "pilot"),
        ("methods", "simulation_full"),
        ("pilot", "missing"),
    ]:
        with pytest.raises(SystemExit) as failure:
            main([command, str(CONFIGS / f"{name}.yaml"), str(tmp_path / "out")])
        assert failure.value.code == 2 and "error:" in capsys.readouterr().err
        assert not (tmp_path / "out").exists()


def test_json_concurrent_writers_and_symlink(tmp_path):
    path = tmp_path / "run.json"

    def publish(value):
        try:
            save_json(path, value)
        except FileExistsError:
            return None
        return value

    with ThreadPoolExecutor(max_workers=2) as pool:
        winners = [n for n in pool.map(publish, [1, 2]) if n is not None]
    assert winners == [int(path.read_text())]
    alias = tmp_path / "link"
    alias.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        save_json(alias / "other.json", {})
    assert not (tmp_path / "other.json").exists()
