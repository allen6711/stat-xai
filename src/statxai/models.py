"""Binary estimators with positive outcomes in probability column 1."""

import warnings

import numpy as np
from sklearn.ensemble import RandomForestClassifier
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


def fit_model(name, x_train, y_train, parameters, seed):
    if (
        x_train.ndim != 2
        or y_train.shape != (len(x_train),)
        or not np.isfinite(x_train).all()
        or not np.array_equal(np.unique(y_train), [0, 1])
    ):
        raise ValueError("Expected finite training data with aligned class labels 0 and 1")
    if name == "logistic":
        model = fit_logistic(x_train, y_train, parameters, seed)
    elif name == "forest":
        model = RandomForestClassifier(random_state=seed, n_jobs=1, **parameters)
        model.fit(x_train, y_train)
    elif name == "xgboost":
        from xgboost import XGBClassifier

        model = XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=seed,
            n_jobs=1,
            **parameters,
        )
        model.fit(x_train, y_train)
    else:
        raise ValueError(f"Unsupported model {name}")
    if model.classes_.tolist() != [0, 1]:
        raise ValueError("Expected class labels 0 and 1")
    return model


def positive_probability(model, x):
    # Preserve estimator precision for sklearn's dtype-sensitive log_loss.
    probabilities = np.asarray(model.predict_proba(x))
    if (
        probabilities.shape != (len(x), 2)
        or probabilities.dtype.kind not in "fiu"
        or not np.isfinite(probabilities).all()
        or np.any((probabilities < 0) | (probabilities > 1))
    ):
        raise ValueError("Expected two finite class probabilities per observation in [0, 1]")
    return probabilities[:, 1]


# Class 1 denotes benign cases in the WDBC experiments.
benign_probability = positive_probability


def raw_coefficients(model):
    """Express the fitted log-odds in the original measurement units."""
    scaler = model.named_steps["scaler"]
    logistic = model.named_steps["logistic"]
    coefficients = logistic.coef_[0] / scaler.scale_
    intercept = logistic.intercept_[0] - scaler.mean_ @ coefficients
    return float(intercept), coefficients
