"""Standardized logistic regression for the probability of a benign case."""

import warnings

from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def fit_logistic(x_train, y_train, parameters, seed):
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("logistic", LogisticRegression(random_state=seed, **parameters)),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        return model.fit(x_train, y_train)


def raw_coefficients(model):
    """Express the fitted log-odds in the original measurement units."""
    scaler = model.named_steps["scaler"]
    logistic = model.named_steps["logistic"]
    coefficients = logistic.coef_[0] / scaler.scale_
    intercept = logistic.intercept_[0] - scaler.mean_ @ coefficients
    return float(intercept), coefficients
