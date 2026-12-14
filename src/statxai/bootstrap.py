"""Ordinary bootstrap refits on one training partition with fixed evaluation cases."""

from time import perf_counter

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from .attribution import global_importance, linear_shapley
from .datasets import DataSplit
from .io import validate_bootstrap, validate_config
from .metrics import compare_rankings, feature_summaries, prediction_metrics, summarize
from .models import fit_logistic, raw_coefficients


def bootstrap_indices(n_train, refits, seed):
    validate_bootstrap(refits, seed)
    rng = np.random.default_rng(seed)
    for _ in range(refits):
        yield rng.integers(0, n_train, size=n_train)


def _fit_record(data, config, indices, background_mean, replicate):
    labels = data.y_train[indices]
    if np.unique(labels).size != 2:
        raise ValueError(f"Replicate {replicate} contains only one class")
    try:
        model = fit_logistic(
            data.x_train[indices], labels, config["models"]["logistic"], config["model_seed"]
        )
    except ConvergenceWarning as error:
        raise RuntimeError(
            f"Logistic regression failed to converge in replicate {replicate}"
        ) from error
    probabilities = model.predict_proba(data.x_eval)[:, 1]
    intercept, coefficients = raw_coefficients(model)
    baseline, contributions = linear_shapley(
        data.x_eval, background_mean, intercept, coefficients
    )
    logits = model.decision_function(data.x_eval)
    error = np.abs(baseline + contributions.sum(axis=1) - logits).max()
    if not np.isfinite(error) or error > 1e-10:
        raise ArithmeticError(f"Shapley additivity failed in replicate {replicate}")

    return {
        "replicate": replicate,
        "train_indices": data.train_indices[indices].tolist(),
        "iterations": int(model.named_steps["logistic"].n_iter_[0]),
        "intercept": intercept,
        "coefficients": coefficients.tolist(),
        **prediction_metrics(data.y_eval, probabilities),
        "methods": {
            "shapley": {
                "baseline": baseline,
                "max_additivity_error": float(error),
                "values": global_importance(contributions).tolist(),
            }
        },
    }


def evaluate(data: DataSplit, config):
    validate_config(config, n_features=data.x_train.shape[1])
    start = perf_counter()
    n_train = len(data.y_train)
    background_mean = data.x_train.mean(axis=0)
    ks = config["k"]
    draws = bootstrap_indices(n_train, config["refits"], config["bootstrap_seed"])
    refits = []
    comparisons = []
    with threadpool_limits(limits=1):
        reference = _fit_record(data, config, np.arange(n_train), background_mean, 0)
        original = reference["methods"]["shapley"]["values"]
        for replicate, indices in enumerate(draws, start=1):
            record = _fit_record(data, config, indices, background_mean, replicate)
            shapley = record["methods"]["shapley"]
            agreement = compare_rankings(original, shapley["values"], ks)
            shapley.update(agreement)
            comparisons.append(agreement)
            refits.append(record)

    summary = {key: summarize(row[key] for row in refits) for key in ("auroc", "log_loss")}
    summary["shapley"] = {
        key: summarize(row[key] for row in comparisons) for key in comparisons[0]
    }
    for k in ks:
        key = f"exact_{k}"
        summary["shapley"][key]["matches"] = sum(row[key] for row in comparisons)
    vectors = [row["methods"]["shapley"]["values"] for row in refits]
    features = feature_summaries(data.feature_names, original, vectors, ks)
    return {
        "config": config,
        "model": "logistic",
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
