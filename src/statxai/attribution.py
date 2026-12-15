"""Interventional feature contributions and signed changes in held-out log loss."""

import numpy as np

from .models import benign_probability
from .validation import positive_count, validate_donors, validate_seed


def donor_indices(n_train, count, seed):
    validate_donors(count, n_train)
    validate_seed(seed, "donor_seed")
    return np.random.default_rng(seed).choice(n_train, count, replace=False)


def linear_shapley(x_eval, background_mean, intercept, coefficients):
    """Use the original training mean, even when the fitted scaler changes."""
    if (
        x_eval.ndim != 2
        or not x_eval.size
        or np.shape(background_mean) != (x_eval.shape[1],)
        or np.shape(coefficients) != (x_eval.shape[1],)
        or not np.isfinite(x_eval).all()
        or not np.isfinite([background_mean, coefficients]).all()
        or not np.isfinite(intercept)
    ):
        raise ValueError("Expected finite, aligned features, background and coefficients")
    baseline = intercept + background_mean @ coefficients
    contributions = (x_eval - background_mean) * coefficients
    return float(baseline), contributions


def tree_shapley(name, model, x_eval, donors):
    """Explain forest class-1 probabilities or XGBoost raw margins."""
    if name not in ("forest", "xgboost"):
        raise ValueError(f"Tree SHAP does not support {name}")
    validate_donors(len(donors))
    import shap

    explainer = shap.TreeExplainer(
        model,
        data=donors.astype(np.float32),
        feature_perturbation="interventional",
        model_output="raw",
    )
    if name == "forest":
        # SHAP 0.49.1 rounds splits to float32. sklearn compares float32 inputs
        # to double thresholds, so an upward-rounded split must move down one ULP.
        thresholds = explainer.model.thresholds
        rounded = thresholds.astype(np.float32)
        upward = rounded > thresholds
        thresholds[upward] = np.nextafter(rounded[upward], np.float32(-np.inf))

    values = explainer.shap_values(x_eval, check_additivity=True)
    if name == "forest":
        return float(explainer.expected_value[1]), values[:, :, 1]
    return float(explainer.expected_value), values


def global_importance(contributions):
    return np.abs(contributions).mean(axis=0)


def binary_loss(labels, probabilities):
    """Per-case negative log likelihood in nats."""
    labels = np.asarray(labels)
    p = np.asarray(probabilities, dtype=float)
    # SAGE has a scalar empty-coalition prediction. Permutation batches end in cases.
    if (
        labels.ndim != 1
        or not labels.size
        or not np.isin(labels, [0, 1]).all()
        or (p.ndim and p.shape[-1] != labels.size)
        or not np.isfinite(p).all()
        or np.any((p < 0) | (p > 1))
    ):
        raise ValueError("Expected binary labels and aligned finite probabilities in [0, 1]")
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return -np.where(labels, np.log(p), np.log1p(-p))


def permutation_importance(model, x_eval, labels, repeats, seed):
    positive_count(repeats, "permutations")
    validate_seed(seed, "attribution_seed")
    rng = np.random.default_rng(seed)
    baseline = binary_loss(labels, benign_probability(model, x_eval)).mean()
    n, p = x_eval.shape
    # Batch all one-column interventions into one prediction call.
    shuffled = np.broadcast_to(x_eval, (p, repeats, n, p)).copy()
    for feature in range(p):
        for trial in shuffled[feature]:
            trial[:, feature] = rng.permutation(x_eval[:, feature])
    probabilities = benign_probability(model, shuffled.reshape(-1, p)).reshape(p, repeats, n)
    return binary_loss(labels, probabilities).mean(axis=(1, 2)) - baseline


def marginal_sage(model, x_eval, labels, donors, orders, seed):
    """Allocate loss reductions along independent random orders for each case."""
    positive_count(orders, "orders")
    positive_count(len(donors), "donors")
    validate_seed(seed, "attribution_seed")
    n, p = x_eval.shape
    if donors.ndim != 2 or donors.shape[1] != p or np.shape(labels) != (n,):
        raise ValueError("Expected aligned evaluation cases, labels and donors")
    rng = np.random.default_rng(seed)
    paths = rng.random((orders * n, p)).argsort(axis=1)
    rows = np.arange(len(paths))
    cases = rows % n
    # Each donor supplies all missing coordinates jointly throughout a path.
    hybrids = np.broadcast_to(donors, (len(paths), len(donors), p)).astype(
        np.result_type(x_eval, donors), order="C"
    )
    empty_probability = benign_probability(model, donors).mean(dtype=float)
    previous = binary_loss(labels[cases], empty_probability)
    importance = np.zeros(p)
    for features in paths.T:
        hybrids[rows, :, features] = x_eval[cases, features, None]
        probabilities = benign_probability(model, hybrids.reshape(-1, p))
        # Marginalize probabilities before applying the nonlinear loss.
        marginal = probabilities.reshape(len(paths), -1).mean(axis=1, dtype=float)
        current = binary_loss(labels[cases], marginal)
        np.add.at(importance, features, previous - current)
        previous = current
    return importance / len(paths)
