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
from .models import benign_probability, fit_model, raw_coefficients
from .validation import validate_bootstrap, validate_config


def bootstrap_indices(n_train, refits, seed):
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
            output = benign_probability(model, x_eval)
            expected = benign_probability(model, donors).mean()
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


def _fit_record(data, config, name, indices, background_mean, donors, replicate):
    labels = data.y_train[indices]
    if np.unique(labels).size != 2:
        raise ValueError(f"Replicate {replicate} contains only one class")
    try:
        model = fit_model(
            name, data.x_train[indices], labels, config["models"][name], config["model_seed"]
        )
    except ConvergenceWarning as error:
        raise RuntimeError(
            f"Logistic regression failed to converge in replicate {replicate}"
        ) from error
    x, y = data.x_eval, data.y_eval
    probabilities = benign_probability(model, x)
    record = {
        "replicate": replicate,
        "train_indices": data.train_indices[indices].tolist(),
        **prediction_metrics(y, probabilities),
    }
    if name == "logistic":
        intercept, coefficients = raw_coefficients(model)
        record.update(
            iterations=int(model.named_steps["logistic"].n_iter_[0]),
            intercept=intercept,
            coefficients=coefficients.tolist(),
        )

    methods = {}
    if "shapley" in config["methods"]:
        methods["shapley"] = _shapley_record(name, model, x, background_mean, donors)
    if "permutation" in config["methods"]:
        values = permutation_importance(
            model, x, y, config["permutations"], config["attribution_seed"]
        )
        methods["permutation"] = {"values": values.tolist()}
    if "sage" in config["methods"]:
        values = marginal_sage(
            model, x, y, donors, config["orders"], config["attribution_seed"]
        )
        empty_risk = binary_loss(y, benign_probability(model, donors).mean(dtype=float)).mean()
        full_risk = binary_loss(y, probabilities).mean()
        error = abs(values.sum() - (empty_risk - full_risk))
        if not np.isfinite(error) or error > 1e-10:
            raise ArithmeticError(f"SAGE efficiency failed in replicate {replicate}: {error}")
        methods["sage"] = {
            "empty_risk": float(empty_risk),
            "full_risk": float(full_risk),
            "efficiency_error": float(error),
            "values": values.tolist(),
        }
    record["methods"] = methods
    if len(methods) > 1:
        record["rank_agreement"] = {
            f"{a}_vs_{b}": compare_rankings(
                methods[a]["values"], methods[b]["values"], config["k"]
            )
            for a, b in combinations(methods, 2)
        }
    return record


def _summaries(names, reference, refits, ks):
    summary = {key: summarize(row[key] for row in refits) for key in ("auroc", "log_loss")}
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
        for k in ks:
            key = f"exact_{k}"
            summary[method][key]["matches"] = sum(row[key] for row in comparisons)
        features.extend(feature_summaries(names, original["values"], vectors, ks, method))
    return summary, features


def evaluate(data: DataSplit, config, model_name="logistic"):
    n_train = len(data.y_train)
    validate_config(config, n_features=data.x_train.shape[1], n_train=n_train)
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

    draws = bootstrap_indices(n_train, config["refits"], config["bootstrap_seed"])
    with threadpool_limits(limits=1):
        reference = _fit_record(
            data, config, model_name, np.arange(n_train), background_mean, donors, 0
        )
        refits = [
            _fit_record(data, config, model_name, indices, background_mean, donors, replicate)
            for replicate, indices in enumerate(draws, start=1)
        ]
    summary, features = _summaries(data.feature_names, reference, refits, config["k"])
    result = {
        "config": config,
        "model": model_name,
        "dataset": "Wisconsin Diagnostic Breast Cancer",
        "n_train": n_train,
        "n_test": len(data.y_eval),
        "classes": ["malignant", "benign"],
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
    return result
