"""Check each tree output against the fitted estimator, including the donor baseline."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit
from sklearn.metrics import log_loss

from statxai.attribution import donor_indices, tree_shapley
from statxai.bootstrap import bootstrap_indices
from statxai.datasets import wdbc
from statxai.io import load_config
from statxai.metrics import prediction_metrics
from statxai.models import benign_probability, fit_model

pytestmark = pytest.mark.usefixtures("scientific_environment")
CONFIG = Path(__file__).parents[1] / "configs/attribution.yaml"


def check_reconstruction(name):
    config = load_config(CONFIG)
    data = wdbc(config["split_seed"], config["test_fraction"])
    rows = donor_indices(len(data.x_train), config["donors"], config["donor_seed"])
    donors = data.x_train[rows]
    x = data.x_eval
    previous = None
    for _ in range(2):
        model = fit_model(name, data.x_train, data.y_train, config["models"][name], 42)
        base, values = tree_shapley(name, model, x, donors)
        assert values.shape == x.shape
        np.testing.assert_array_equal(model.classes_, [0, 1])
        assert model.n_jobs == 1
        native = model.predict_proba(x)[:, 1]
        probabilities = benign_probability(model, x)
        assert probabilities.dtype == native.dtype
        assert prediction_metrics(data.y_eval, probabilities)["log_loss"] == log_loss(
            data.y_eval, native
        )
        if name == "forest":
            expected = model.predict_proba(donors)[:, 1]
            output = model.predict_proba(x)[:, 1]
            tolerance = 1e-6
        else:
            expected = model.predict(donors, output_margin=True)
            output = model.predict(x, output_margin=True)
            np.testing.assert_allclose(expit(output), model.predict_proba(x)[:, 1], atol=1e-7)
            tolerance = 1e-5
        np.testing.assert_allclose(base, expected.mean(dtype=float), atol=tolerance, rtol=0)
        np.testing.assert_allclose(base + values.sum(axis=1), output, atol=tolerance, rtol=0)
        if previous is not None:
            np.testing.assert_array_equal(values, previous)
        previous = values


def test_forest_probability_reconstruction():
    check_reconstruction("forest")


def test_xgboost_raw_margin_in_fresh_process():
    subprocess.run([sys.executable, __file__], check=True)


def test_forest_upward_rounded_midpoint():
    config = load_config(CONFIG)
    data = wdbc(42, 0.25)
    indices = list(bootstrap_indices(len(data.y_train), 3, 2026))[-1]
    model = fit_model(
        "forest", data.x_train[indices], data.y_train[indices], config["models"]["forest"], 42
    )
    # In refit 3 the mean texture of evaluation case 66 rounds up to a split boundary.
    x = data.x_eval[[66]]
    donors = data.x_train[donor_indices(len(data.y_train), 16, 700)]
    output = model.predict_proba(x)[0, 1]
    base, values = tree_shapley("forest", model, x, donors)
    assert base + values.sum() == pytest.approx(output, abs=1e-6)
    assert model.predict_proba(x)[0, 1] == output


def test_donors_are_reproducible_without_replacement():
    first = donor_indices(426, 16, 700)
    np.testing.assert_array_equal(first, donor_indices(426, 16, 700))
    assert len(np.unique(first)) == 16
    assert np.all((0 <= first) & (first < 426))


@pytest.mark.parametrize("count", [0, -1, 101, 1.5, True])
def test_invalid_donors(count):
    with pytest.raises(ValueError, match="donors"):
        donor_indices(426, count, 700)


def test_donor_count_cannot_exceed_sample_size():
    with pytest.raises(ValueError, match="donors"):
        donor_indices(4, 5, 700)


def test_unsupported_tree_model():
    with pytest.raises(ValueError, match="logistic"):
        tree_shapley("logistic", None, None, None)


if __name__ == "__main__":
    # The macOS loader reads the OpenMP search path at process startup.
    check_reconstruction("xgboost")
