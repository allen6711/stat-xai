from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from statxai.attribution import global_importance, linear_shapley
from statxai.bootstrap import bootstrap_indices, evaluate
from statxai.datasets import wdbc
from statxai.io import load_config
from statxai.models import fit_logistic, raw_coefficients


@pytest.fixture(scope="module")
def config():
    return load_config(Path(__file__).parents[1] / "configs/pilot.yaml")


@pytest.fixture(scope="module")
def data(config):
    return wdbc(config["split_seed"], config["test_fraction"])


def test_stratified_split(data):
    dataset = load_breast_cancer()
    assert dataset.target_names.tolist() == ["malignant", "benign"]
    assert data.x_train.shape == (426, 30)
    assert data.x_eval.shape == (143, 30)
    assert data.feature_names == dataset.feature_names.tolist()
    np.testing.assert_array_equal(np.bincount(data.y_train), [159, 267])
    np.testing.assert_array_equal(np.bincount(data.y_eval), [53, 90])
    indices = np.concatenate([data.train_indices, data.eval_indices])
    np.testing.assert_array_equal(np.sort(indices), np.arange(569))
    np.testing.assert_array_equal(np.vstack([data.x_train, data.x_eval]), dataset.data[indices])
    np.testing.assert_array_equal(np.r_[data.y_train, data.y_eval], dataset.target[indices])
    np.testing.assert_array_equal(wdbc(42, 0.25).train_indices, data.train_indices)


def test_raw_coefficients_recover_benign_probabilities(data, config):
    model = fit_logistic(
        data.x_train, data.y_train, config["models"]["logistic"], config["model_seed"]
    )
    np.testing.assert_array_equal(model.classes_, [0, 1])
    np.testing.assert_allclose(model.named_steps["scaler"].mean_, data.x_train.mean(axis=0))
    intercept, coefficients = raw_coefficients(model)
    logits = intercept + data.x_eval @ coefficients
    np.testing.assert_allclose(logits, model.decision_function(data.x_eval), atol=1e-12)
    probabilities = model.predict_proba(data.x_eval)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    np.testing.assert_allclose(expit(logits), probabilities[:, 1], atol=1e-14)


def test_shapley_additivity_with_different_scaler_and_background(data, config):
    model = fit_logistic(
        data.x_train[:200],
        data.y_train[:200],
        config["models"]["logistic"],
        config["model_seed"],
    )
    background = data.x_train.mean(axis=0)
    baseline, values = linear_shapley(data.x_eval, background, *raw_coefficients(model))
    assert baseline == pytest.approx(model.decision_function(background[None, :])[0])
    np.testing.assert_allclose(
        baseline + values.sum(axis=1), model.decision_function(data.x_eval), atol=1e-12
    )
    transformed = model.named_steps["scaler"].transform
    expected = (transformed(data.x_eval) - transformed(background[None, :])) * model[-1].coef_
    np.testing.assert_allclose(values, expected, atol=1e-12)
    np.testing.assert_allclose(global_importance(values), np.abs(expected).mean(axis=0))


def test_bootstrap_draws_are_reproducible_and_with_replacement():
    draws = np.array(list(bootstrap_indices(426, 5, 2026)))
    expected = np.random.default_rng(2026).choice(426, size=(5, 426), replace=True)
    np.testing.assert_array_equal(draws, expected)
    np.testing.assert_array_equal(draws[:2], list(bootstrap_indices(426, 2, 2026)))
    assert all(np.unique(draw).size < 426 for draw in draws)
    with pytest.raises(ValueError, match="refit"):
        list(bootstrap_indices(426, 0, 2026))


def test_bootstrap_refits_scaler_and_keeps_original_background(data, config):
    run = evaluate(data, {**config, "refits": 2})
    background = data.x_train.mean(axis=0)
    np.testing.assert_allclose(run["background_mean"], background)
    draws = bootstrap_indices(len(data.y_train), 2, config["bootstrap_seed"])
    for row, indices in zip(run["records"][1:], draws, strict=True):
        np.testing.assert_array_equal(row["train_indices"], data.train_indices[indices])
        scaler = StandardScaler().fit(data.x_train[indices])
        logistic = LogisticRegression(
            **config["models"]["logistic"], random_state=config["model_seed"]
        ).fit(scaler.transform(data.x_train[indices]), data.y_train[indices])
        coefficients = logistic.coef_[0] / scaler.scale_
        np.testing.assert_allclose(row["coefficients"], coefficients, atol=1e-10)
        expected = np.abs((data.x_eval - background) * coefficients).mean(axis=0)
        np.testing.assert_allclose(row["methods"]["shapley"]["values"], expected, atol=1e-10)


def test_summaries_exclude_reference(data, config):
    run = evaluate(data, {**config, "refits": 5})
    reference, *refits = run["records"]
    assert reference["replicate"] == 0
    assert run["completed"] == len(refits) == 5
    for key in ("auroc", "log_loss"):
        scores = [row[key] for row in refits]
        summary = run["summary"][key]
        assert summary["n"] == 5
        assert summary["mean"] == pytest.approx(np.mean(scores))
        assert summary["sd"] == pytest.approx(np.std(scores, ddof=1))
    vectors = [row["methods"]["shapley"]["values"] for row in refits]
    np.testing.assert_allclose([f["mean"] for f in run["features"]], np.mean(vectors, axis=0))
    for k in config["k"]:
        counts = run["summary"]["shapley"][f"exact_{k}"]
        assert counts["n"] == 5
        assert counts["matches"] == sum(r["methods"]["shapley"][f"exact_{k}"] for r in refits)
        assert sum(f[f"frequency_{k}"] for f in run["features"]) == pytest.approx(k)
