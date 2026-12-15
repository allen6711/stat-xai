"""Paired training resamples with fixed evaluation cases and original backgrounds."""

from itertools import combinations
from time import perf_counter

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from .attribution import (
    binary_loss,
    donor_indices,
    global_importance,
    linear_shapley,
    marginal_sage,
    permutation_importance,
    tree_shapley,
)
from .datasets import DataSplit
from .metrics import compare_rankings, feature_summaries, prediction_metrics, summarize
from .models import fit_model, positive_probability, raw_coefficients
from .validation import positive_count, validate_bootstrap, validate_config


def bootstrap_indices(n_train, refits, seed):
    positive_count(n_train, "n_train")
    validate_bootstrap(refits, seed)
    rng = np.random.default_rng(seed)
    for _ in range(refits):
        yield rng.integers(0, n_train, size=n_train)


def _shapley_record(name, model, x_eval, background_mean, donors):
    if name == "logistic":
        baseline, contributions = linear_shapley(
            x_eval, background_mean, *raw_coefficients(model)
        )
        output = model.decision_function(x_eval)
        expected = model.decision_function(background_mean[None, :])[0]
        tolerance = 1e-10
    else:
        baseline, contributions = tree_shapley(name, model, x_eval, donors)
        if name == "forest":
            output = positive_probability(model, x_eval)
            expected = positive_probability(model, donors).mean()
            tolerance = 1e-6
        else:
            output = model.predict(x_eval, output_margin=True)
            expected = model.predict(donors, output_margin=True).mean(dtype=float)
            tolerance = 1e-5

    if not np.isclose(baseline, expected, atol=tolerance, rtol=0):
        raise ArithmeticError(f"{name} Shapley baseline differs from mean background output")
    error = np.abs(baseline + contributions.sum(axis=1) - output).max()
    if not np.isfinite(error) or error > tolerance:
        raise ArithmeticError(f"{name} Shapley reconstruction error {error}")
    return {
        "baseline": baseline,
        "max_additivity_error": float(error),
        "values": global_importance(contributions).tolist(),
    }


def _loss_record(method, model, data, config, donors, seed, probabilities):
    x, y = data.x_eval, data.y_eval
    if method == "permutation":
        values = permutation_importance(model, x, y, config["permutations"], seed)
        return {"values": values.tolist()}
    values = marginal_sage(model, x, y, donors, config["orders"], seed)
    empty_risk = binary_loss(y, positive_probability(model, donors).mean(dtype=float)).mean()
    full_risk = binary_loss(y, probabilities).mean()
    error = abs(values.sum() - (empty_risk - full_risk))
    if not np.isfinite(error) or error > 1e-10:
        raise ArithmeticError(f"SAGE efficiency failed for attribution seed {seed}: {error}")
    return {
        "empty_risk": float(empty_risk),
        "full_risk": float(full_risk),
        "efficiency_error": float(error),
        "values": values.tolist(),
    }


def _fit_record(data, config, name, indices, background_mean, donors, replicate, timed):
    labels = data.y_train[indices]
    if np.unique(labels).size != 2:
        raise ValueError(f"Replicate {replicate} contains only one class")
    start = perf_counter()
    try:
        model = fit_model(
            name, data.x_train[indices], labels, config["models"][name], config["model_seed"]
        )
    except ConvergenceWarning as error:
        raise RuntimeError(
            f"Logistic regression failed to converge in replicate {replicate}"
        ) from error
    x, y = data.x_eval, data.y_eval
    probabilities = positive_probability(model, x)
    fit_seconds = perf_counter() - start
    record = {
        "replicate": replicate,
        "train_indices": data.train_indices[indices].tolist(),
        **prediction_metrics(y, probabilities),
    }
    if timed:
        record["fit_predict_seconds"] = fit_seconds
    if name == "logistic":
        intercept, coefficients = raw_coefficients(model)
        record.update(
            iterations=int(model.named_steps["logistic"].n_iter_[0]),
            intercept=intercept,
            coefficients=coefficients.tolist(),
        )

    methods = {}
    for method in config["methods"]:
        start = perf_counter()
        if method == "shapley":
            output = _shapley_record(name, model, x, background_mean, donors)
        else:
            output = _loss_record(
                method, model, data, config, donors, config["attribution_seed"], probabilities
            )
        if timed:
            output["seconds"] = perf_counter() - start
        methods[method] = output
    record["methods"] = methods
    if len(methods) > 1:
        record["rank_agreement"] = {
            f"{a}_vs_{b}": compare_rankings(
                methods[a]["values"], methods[b]["values"], config["k"]
            )
            for a, b in combinations(methods, 2)
        }
    return record, model


def _fixed_fit_checks(model, data, config, donors, reference):
    # Only the attribution RNG varies, including for SAGE's efficiency check.
    probabilities = positive_probability(model, data.x_eval)
    checks = []
    for method in ("permutation", "sage"):
        original = reference["methods"][method]["values"]
        for seed in config["check_seeds"]:
            start = perf_counter()
            output = _loss_record(method, model, data, config, donors, seed, probabilities)
            checks.append(
                {
                    "method": method,
                    "seed": seed,
                    "seconds": perf_counter() - start,
                    **output,
                    **compare_rankings(original, output["values"], config["k"]),
                }
            )
    return checks


def _summaries(names, reference, refits, ks):
    summary = {key: summarize(row[key] for row in refits) for key in ("auroc", "log_loss")}
    if "fit_predict_seconds" in reference:
        summary["fit_predict_seconds"] = summarize(row["fit_predict_seconds"] for row in refits)
    features = []
    for method, original in reference["methods"].items():
        rows = [record["methods"][method] for record in refits]
        vectors = [row["values"] for row in rows]
        comparisons = []
        for row in rows:
            agreement = compare_rankings(original["values"], row["values"], ks)
            row.update(agreement)
            comparisons.append(agreement)
        summary[method] = {
            key: summarize(row[key] for row in comparisons) for key in comparisons[0]
        }
        if "seconds" in original:
            summary[method]["seconds"] = summarize(row["seconds"] for row in rows)
        for k in ks:
            key = f"exact_{k}"
            summary[method][key]["matches"] = sum(row[key] for row in comparisons)
        features.extend(feature_summaries(names, original["values"], vectors, ks, method))
    return summary, features


def evaluate(
    data: DataSplit,
    config,
    model_name="logistic",
    *,
    timed=False,
    fixed_fit=False,
    bootstrap_seed=None,
):
    n_train = len(data.y_train)
    n_eval = len(data.y_eval)
    for x, y, indices in (
        (data.x_train, data.y_train, data.train_indices),
        (data.x_eval, data.y_eval, data.eval_indices),
    ):
        if (
            x.shape != (len(y), len(data.feature_names))
            or y.ndim != 1
            or indices.shape != y.shape
            or indices.dtype.kind not in "iu"
            or not np.isfinite(x).all()
            or not np.isin(y, [0, 1]).all()
        ):
            raise ValueError("Expected finite, aligned features, binary labels and row IDs")
    if (
        np.unique(np.concatenate((data.train_indices, data.eval_indices))).size
        != n_train + n_eval
    ):
        raise ValueError("Training and evaluation row IDs must be unique and disjoint")
    validate_config(config, n_features=data.x_train.shape[1], n_train=n_train)
    if "bootstrap_seed" in config:
        if bootstrap_seed is not None:
            raise ValueError("The bootstrap seed is already configured")
        bootstrap_seed = config["bootstrap_seed"]
    validate_bootstrap(config["refits"], bootstrap_seed)
    if np.unique(data.y_eval).size != 2:
        raise ValueError("Evaluation requires both classes for AUROC")
    if model_name not in config["models"]:
        raise ValueError(f"No configuration for model {model_name}")
    start = perf_counter()
    background_mean = data.x_train.mean(axis=0)
    donor_rows = None
    donors = None
    if "sage" in config["methods"] or (
        model_name != "logistic" and "shapley" in config["methods"]
    ):
        donor_rows = donor_indices(n_train, config["donors"], config["donor_seed"])
        donors = data.x_train[donor_rows]

    draws = bootstrap_indices(n_train, config["refits"], bootstrap_seed)
    with threadpool_limits(limits=1):
        reference, model = _fit_record(
            data, config, model_name, np.arange(n_train), background_mean, donors, 0, timed
        )
        if fixed_fit:
            checks = _fixed_fit_checks(model, data, config, donors, reference)
        refits = []
        for replicate, indices in enumerate(draws, start=1):
            row, _ = _fit_record(
                data, config, model_name, indices, background_mean, donors, replicate, timed
            )
            refits.append(row)
    summary, features = _summaries(data.feature_names, reference, refits, config["k"])
    result = {
        "config": config,
        "model": model_name,
        "dataset": data.dataset,
        "n_train": n_train,
        "n_test": len(data.y_eval),
        "classes": list(data.classes),
        "train_class_counts": np.bincount(data.y_train).tolist(),
        "eval_class_counts": np.bincount(data.y_eval).tolist(),
        "eval_indices": data.eval_indices.tolist(),
        "names": data.feature_names,
        "background_mean": background_mean.tolist(),
        "records": [reference, *refits],
        "completed": len(refits),
        "summary": summary,
        "features": features,
        "seconds": perf_counter() - start,
    }
    if donor_rows is not None:
        result["donor_indices"] = data.train_indices[donor_rows].tolist()
    if fixed_fit:
        result["fixed_fit"] = checks
    return result
