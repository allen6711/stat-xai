"""Nested bootstrap simulation with one independent dataset per task."""

import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .bootstrap import evaluate
from .generator import dataset_seeds, design, generate
from .io import execution_metadata, save_json, source_revision

GROUP = ["setting", "n", "rho", "interaction"]


def dataset_summary(run):
    records = run["records"]
    summary = run["summary"]
    values = np.array([record["methods"]["shapley"]["values"] for record in records])
    proxy = run["names"].index("proxy")
    noise = values[:, proxy + 1 :]
    return {
        "reference_auroc": records[0]["auroc"],
        "auroc": summary["auroc"]["mean"],
        "auroc_sd": summary["auroc"]["sd"],
        "proxy": float(values[0, proxy]),
        "signal": float(values[0, 0]),
        "noise": float(noise[0].mean()),
        "proxy_refit": float(values[1:, proxy].mean()),
        "noise_refit": float(noise[1:].mean()),
        **{key: stats["mean"] for key, stats in summary["shapley"].items()},
    }


def trial(config, setting, repeat, parameters):
    start = perf_counter()
    dgp, seed = dataset_seeds(config["seed"], setting, repeat)
    with threadpool_limits(limits=1):
        data = generate(*parameters, config, np.random.default_rng(dgp))
        run = evaluate(data, config, bootstrap_seed=seed)
    row = {
        "setting": setting,
        "repeat": repeat,
        "n": parameters[0],
        "rho": parameters[1],
        "interaction": parameters[2],
        "refits": run["completed"],
        **dataset_summary(run),
    }
    row["seconds"] = perf_counter() - start
    return row


def aggregate(frame):
    """Compute Monte Carlo uncertainty across datasets, after averaging inner refits."""
    if frame.duplicated(["setting", "repeat"]).any():
        raise ValueError("Duplicate dataset in Monte Carlo aggregation")
    metrics = frame.columns.difference([*GROUP, "repeat", "refits"])
    rows = []
    for keys, group in frame.groupby(GROUP, sort=True):
        row = dict(zip(GROUP, keys, strict=True), completed=len(group))
        for metric in metrics:
            values = group[metric].dropna()
            count = len(values)
            sd = values.std(ddof=1) if count > 1 else np.nan
            row[metric] = values.mean() if count else np.nan
            row[f"{metric}_sd_across"] = sd
            row[f"{metric}_mcse"] = sd / math.sqrt(count) if count > 1 else np.nan
            row[f"{metric}_count"] = count
        rows.append(row)
    return pd.DataFrame(rows)


def _digest(value):
    payload = json.dumps(value, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def run_signature(metadata):
    keys = ("config", "packages", "python", "platform", "source_sha256", "git_commit")
    return _digest({key: metadata[key] for key in keys})


def _validate_row(row, config, setting, repeat, parameters):
    required = {
        "setting": setting,
        "repeat": repeat,
        "n": parameters[0],
        "rho": parameters[1],
        "interaction": parameters[2],
        "refits": config["refits"],
    }
    bounded = {"auroc", "reference_auroc"}
    bounded.update(f"{key}_{k}" for key in ("exact", "jaccard") for k in config["k"])
    correlations = {"spearman", "kendall"}
    metrics = (
        bounded
        | correlations
        | {"auroc_sd", "signal", "proxy", "noise", "proxy_refit", "noise_refit", "seconds"}
    )
    if not isinstance(row, dict) or row.keys() != required.keys() | metrics:
        raise ValueError("Invalid dataset row schema")
    for key, expected in required.items():
        if type(row[key]) is not type(expected) or row[key] != expected:
            raise ValueError(f"Unexpected dataset {key}")
    for key in metrics:
        value = row[key]
        if key == "auroc_sd" and config["refits"] == 1:
            if value is not None:
                raise ValueError("One refit has no sample SD")
            continue
        if key in correlations and value is None:
            continue
        lower = -1 if key in correlations else 0
        upper = 1 if key in bounded or key in correlations else math.inf
        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or not lower <= value <= upper
        ):
            raise ValueError(f"Invalid dataset metric {key}")


def _checkpoint(task):
    config, setting, repeat, parameters, folder = task
    path = folder / f"{setting}-{repeat}.json"
    cached = path.exists()
    try:
        if cached:
            saved = json.loads(path.read_bytes())
            if not isinstance(saved, dict) or saved.keys() != {"signature", "row", "sha256"}:
                raise ValueError("Invalid checkpoint schema")
            row = saved["row"]
            if saved["signature"] != folder.name or saved["sha256"] != _digest(row):
                raise ValueError("Incompatible checkpoint signature or checksum")
        else:
            row = trial(config, setting, repeat, parameters)
        _validate_row(row, config, setting, repeat, parameters)
    except (ValueError, ArithmeticError, RuntimeError) as error:
        raise ValueError(f"Dataset {setting}-{repeat} failed: {error}") from error
    if not cached:
        save_json(path, {"signature": folder.name, "row": row, "sha256": _digest(row)})
    return row, cached


def _preflight(output):
    if output.is_symlink() or (
        output.exists() and (not output.is_dir() or any(output.iterdir()))
    ):
        raise FileExistsError(f"{output} must be a new or empty directory")


def _publish(output, datasets, settings, manifest, start):
    # Validate round trips on the same filesystem before publishing the directory.
    with TemporaryDirectory(dir=output.parent, prefix=".statxai-", suffix=".tmp") as tmp:
        stage = Path(tmp) / "archive"
        stage.mkdir()
        checksums = {}
        for name, frame in (("datasets.csv", datasets), ("settings.csv", settings)):
            path = stage / name
            frame.to_csv(path, index=False)
            restored = pd.read_csv(path, float_precision="round_trip")
            if not restored.equals(frame):
                raise RuntimeError(f"CSV validation failed for {name}")
            checksums[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest.update(files=checksums, seconds=perf_counter() - start)
        save_json(stage / "run.json", manifest)
        _preflight(output)
        stage.rename(output)


def simulate(config, output):
    start = perf_counter()
    output = Path(output)
    _preflight(output)
    grid = design(config)
    metadata = {"config": config, **execution_metadata(config), **source_revision()}
    signature = run_signature(metadata)
    folder = output.parent / ".statxai-checkpoints" / output.name / signature
    if any(p.is_symlink() for p in (folder, folder.parent, folder.parent.parent)):
        raise ValueError(f"Symlinked checkpoint directory in {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    tasks = [
        (config, setting, repeat, parameters, folder)
        for setting, parameters in enumerate(grid)
        for repeat in range(config["repetitions"])
    ]
    expected = {f"{setting}-{repeat}.json" for _, setting, repeat, _, _ in tasks}
    # A killed writer may leave an unpublished temporary file.
    if any(
        path.is_symlink()
        or not path.is_file()
        or (path.name not in expected and path.suffix != ".tmp")
        for path in folder.iterdir()
    ):
        raise ValueError(f"Unexpected checkpoint in {folder}")

    if config["workers"] == 1:
        results = list(map(_checkpoint, tasks))
    else:
        with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
            results = list(pool.map(_checkpoint, tasks, chunksize=4))

    # map preserves task order. Explicit column ordering also covers JSON cache hits.
    frame = pd.DataFrame([row for row, _ in results]).sort_index(axis=1)
    for key in ("auroc_sd", "spearman", "kendall"):
        frame[key] = frame[key].astype(float)
    settings = aggregate(frame)
    if (
        len(frame) != len(tasks)
        or len(settings) != len(grid)
        or not (settings["completed"] == config["repetitions"]).all()
    ):
        raise RuntimeError("Incomplete simulation")
    refits = int(frame["refits"].sum())
    manifest = {
        **metadata,
        "signature": signature,
        "planned": len(tasks),
        "completed": len(frame),
        "settings": len(settings),
        "refits": refits,
        "reference_fits": len(frame),
        "model_fits": len(frame) + refits,
        "cached": sum(cached for _, cached in results),
        "dataset_seconds": float(frame["seconds"].sum()),
    }
    _publish(output, frame, settings, manifest, start)
    return manifest
