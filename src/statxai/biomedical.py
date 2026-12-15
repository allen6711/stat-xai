"""Paired WDBC refits on the original, reduced and proxy-augmented training data."""

import json
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.model_selection import train_test_split

from .bootstrap import evaluate
from .datasets import DataSplit, wdbc
from .io import execution_metadata, save_json, source_revision
from .validation import validate_config


def scenarios(data: DataSplit, config):
    validate_config(config, len(data.feature_names), len(data.y_train), biomedical=True)
    if config["subsample_size"] > len(data.y_train) - 2:
        raise ValueError("subsample_size must leave at least two cases for stratification")
    subset, _ = train_test_split(
        np.arange(len(data.y_train)),
        train_size=config["subsample_size"],
        stratify=data.y_train,
        random_state=config["subsample_seed"],
    )
    reduced = replace(
        data,
        x_train=data.x_train[subset],
        y_train=data.y_train[subset],
        train_indices=data.train_indices[subset],
    )

    source = config["proxy_source"]
    if source not in data.feature_names:
        raise ValueError(f"Missing proxy_source feature: {source}")
    column = data.feature_names.index(source)
    training = data.x_train[:, column]
    mean, sd = training.mean(), training.std(ddof=0)
    if not np.isfinite([mean, sd]).all() or sd == 0:
        raise ValueError("proxy_source must be finite and nonconstant in training")
    rho = config["proxy_rho"]
    rng = np.random.default_rng(config["proxy_seed"])

    def augment(x):
        z = (x[:, column] - mean) / sd
        proxy = rho * z + np.sqrt(1 - rho**2) * rng.normal(size=len(x))
        return np.column_stack((x, proxy))

    # One noise stream, training rows first. Both partitions use training moments.
    injected = replace(
        data,
        x_train=augment(data.x_train),
        x_eval=augment(data.x_eval),
        feature_names=[*data.feature_names, f"artificial proxy of {source}"],
    )
    return {"original": data, "subsample": reduced, "injected": injected}


def correlation_pairs(data: DataSplit):
    with np.errstate(invalid="ignore", divide="ignore"):
        correlations = np.corrcoef(data.x_train.T)
    if not np.isfinite(correlations).all():
        raise ValueError("Nonfinite training correlation")
    names = data.feature_names
    return [
        {"left": names[i], "right": names[j], "r": float(correlations[i, j])}
        for i, j in combinations(range(len(names)), 2)
        if abs(correlations[i, j]) >= 0.85
    ]


def _proxy_correlations(injected, source):
    column = injected.feature_names.index(source)
    with np.errstate(invalid="ignore", divide="ignore"):
        results = {
            "training": float(
                np.corrcoef(injected.x_train[:, column], injected.x_train[:, -1])[0, 1]
            ),
            "evaluation": float(
                np.corrcoef(injected.x_eval[:, column], injected.x_eval[:, -1])[0, 1]
            ),
        }
    if not np.isfinite(list(results.values())).all():
        raise ValueError("Nonfinite proxy correlation")
    return results


def _condition_run(condition, data, config, model):
    original = condition == "original"
    run = evaluate(data, config, model, timed=True, fixed_fit=original)
    run["condition"] = condition
    reference = run["records"][0]
    run["method_pairs"] = [
        {"first": a, "second": b, **reference["rank_agreement"][f"{a}_vs_{b}"]}
        for a, b in combinations(config["methods"], 2)
    ]
    if run["completed"] != config["refits"] or len(run["records"]) != config["refits"] + 1:
        raise RuntimeError(f"Incomplete refits for {condition} {model}")
    controls = run.get("fixed_fit", [])
    if len(controls) != (2 * len(config["check_seeds"]) if original else 0):
        raise RuntimeError(f"Incomplete fixed-fit controls for {condition} {model}")
    for row in run["records"]:
        for method in config["methods"]:
            if len(row["methods"][method]["values"]) != len(data.feature_names):
                raise RuntimeError(f"Incomplete {method} vector for {condition} {model}")
    return run


def _preflight(output):
    if output.is_symlink() or (
        output.exists() and (not output.is_dir() or any(output.iterdir()))
    ):
        raise FileExistsError(f"{output} must be a new or empty directory")


def biomedical(config, output):
    output = Path(output)
    _preflight(output)
    start = perf_counter()
    metadata = {**execution_metadata(config), **source_revision()}
    data = wdbc(config["split_seed"], config["test_fraction"])
    conditions = scenarios(data, config)
    proxy = _proxy_correlations(conditions["injected"], config["proxy_source"])
    correlations = {
        f"{condition}_pairs.json": correlation_pairs(sample)
        for condition, sample in conditions.items()
    }
    runs = {}
    for condition, sample in conditions.items():
        for model in config["models"]:
            filename = f"{condition}_{model}.json"
            run = _condition_run(condition, sample, config, model)
            runs[filename] = {**run, "source_sha256": metadata["source_sha256"]}
            print(f"{filename}: {run['completed']} refits in {run['seconds']:.3f}s", flush=True)

    # Keep failed fits out of the archive. Publish the manifest last, after readback.
    _preflight(output)
    for filename, result in {**correlations, **runs}.items():
        path = output / filename
        save_json(path, result)
        if json.loads(path.read_bytes()) != result:
            raise RuntimeError(f"Archive validation failed for {filename}")
    if {path.name for path in output.iterdir()} != runs.keys() | correlations.keys():
        raise RuntimeError("Unexpected files in the biomedical archive")
    manifest = {
        **metadata,
        "config": config,
        "files": list(runs),
        "correlation_files": list(correlations),
        "proxy_correlations": proxy,
        "completed": len(runs),
        "refits": sum(run["completed"] for run in runs.values()),
        "seconds": perf_counter() - start,
    }
    save_json(output / "run.json", manifest)
    return manifest
