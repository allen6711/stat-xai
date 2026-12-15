"""Replay the full study outside pytest and compare with the checked-in artifacts."""

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import sysconfig
from pathlib import Path
from time import perf_counter

import pandas as pd

from .report_data import COLUMNS, LABELS, require
from .simulation import run_signature

# Compare all remaining JSON fields, including protocol, indices and diagnostic values.
PROVENANCE = {
    "started_at_utc",
    "python",
    "platform",
    "packages",
    "source_sha256",
    "git_commit",
    "git_dirty",
}
TIMINGS = {"seconds", "fit_predict_seconds"}
ROW_KEYS = {
    "records": ("replicate",),
    "features": ("method", "feature"),
    "fixed_fit": ("method", "seed"),
    "method_pairs": ("first", "second"),
    "rows": ("rho",),
    "diagnostics": ("rho",),
    "pairs": ("left", "right"),
}
TABLE_KEYS = {
    "pilot": ["feature", "method"],
    "biomedical": ["condition", "model", "method"],
    "features": ["condition", "model", "method", "feature"],
    "fixed_fit": ["condition", "model", "method", "seed"],
    "method_pairs": ["condition", "model", "first", "second"],
    "rank_correlations": ["row"],
    "simulation": ["n", "rho", "interaction"],
}
METRICS = (
    "auroc auroc_sd exact_10 exact_3 exact_5 jaccard_10 jaccard_3 jaccard_5 kendall "
    "noise noise_refit proxy proxy_refit reference_auroc signal spearman"
).split()
STATISTICS = ("", "_sd_across", "_mcse", "_count")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def difference(experiment, record, field, expected, observed):
    absolute = relative = None
    if type(expected) in (int, float) and type(observed) in (int, float):
        absolute = abs(expected - observed)
        if expected:
            relative = absolute / abs(expected)
    return dict(
        experiment=experiment,
        record=record,
        field=field,
        expected=expected,
        observed=observed,
        absolute=absolute,
        relative=relative,
    )


def compare_json(experiment, expected, observed, record="run", field=""):
    """Match structured records by identity, preserving order within feature vectors."""
    if type(expected) is not type(observed):
        yield difference(experiment, record, field, expected, observed)
    elif isinstance(expected, dict):
        ignored = TIMINGS.copy()
        if record == "run" and not field:
            ignored |= PROVENANCE
            if experiment == "simulation/run.json":
                # Recheck the CSV digests separately because timings are included in the bytes.
                ignored |= {"signature", "cached", "dataset_seconds", "files"}
        for key in sorted((expected.keys() | observed.keys()) - ignored):
            path = f"{field}.{key}" if field else key
            if key not in expected or key not in observed:
                yield difference(
                    experiment,
                    record,
                    path,
                    expected.get(key, "<missing>"),
                    observed.get(key, "<missing>"),
                )
            else:
                yield from compare_json(experiment, expected[key], observed[key], record, path)
    elif isinstance(expected, list):
        keys = ROW_KEYS.get(field)
        if keys:

            def index(rows):
                return {tuple(row[k] for k in keys): row for row in rows}

            left, right = index(expected), index(observed)
            require(
                len(left) == len(expected) and len(right) == len(observed),
                f"Duplicate {experiment} {field} keys",
            )
            if list(left) != list(right):
                yield difference(experiment, record, field + ".keys", list(left), list(right))
            for key in left:
                if key not in right:
                    continue
                label = ", ".join(f"{k}={v}" for k, v in zip(keys, key, strict=True))
                yield from compare_json(experiment, left[key], right[key], f"{field}[{label}]")
        else:
            if len(expected) != len(observed):
                yield difference(
                    experiment, record, field + ".length", len(expected), len(observed)
                )
            for i, (x, y) in enumerate(zip(expected, observed, strict=False)):
                if x != y or type(x) is not type(y):
                    yield difference(experiment, record, f"{field}[{i}]", x, y)
    elif expected != observed:
        yield difference(experiment, record, field, expected, observed)


def csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def compare_frame(name, left, right, keys, metrics, errors):
    for frame in (left, right):
        require(frame.columns.tolist() == left.columns.tolist(), f"Schema mismatch in {name}")
        require(not frame.duplicated(keys).any(), f"Duplicate rows in {name}")
        require(not frame.isna().any().any(), f"Missing values in {name}")
    a, b = (frame.set_index(keys)[metrics] for frame in (left, right))
    if not a.index.equals(b.index):
        errors.append(difference(name, "table", "row keys", a.index.tolist(), b.index.tolist()))
    b = b.reindex(a.index)
    for key in a.index.intersection(b.dropna().index):
        for metric in metrics:
            x, y = a.at[key, metric], b.at[key, metric]
            if x != y:
                errors.append(difference(name, str(key), metric, x.item(), y.item()))
    return a.size


def check_aggregation(folder, errors):
    """Use an independent two-pass sample SD implementation on dataset rows."""
    datasets, settings = csv(folder / "datasets.csv"), csv(folder / "settings.csv")
    maxima = dict.fromkeys(STATISTICS, 0.0)
    for row in settings.to_dict("records"):
        group = datasets[datasets.setting == row["setting"]]
        require(len(group) == row["completed"] == 100, "Incomplete setting")
        for metric in METRICS:
            values = group[metric].dropna().tolist()
            count = len(values)
            sd = statistics.stdev(values)
            stats = (statistics.fmean(values), sd, sd / math.sqrt(count), count)
            for suffix, value in zip(STATISTICS, stats, strict=True):
                key = metric + suffix
                delta = abs(row[key] - value)
                maxima[suffix] = max(maxima[suffix], delta)
                if delta > 1e-14:
                    errors.append(difference(str(folder), row["setting"], key, value, row[key]))
    return {suffix.lstrip("_") or "mean": value for suffix, value in maxima.items()}


def compare_simulation(reference, fresh, errors):
    for folder in (reference, fresh):
        manifest = read(folder / "run.json")
        require(
            manifest["signature"] == run_signature(manifest), f"Invalid signature in {folder}"
        )
        require(
            manifest["files"] == {p: sha(folder / p) for p in ("datasets.csv", "settings.csv")},
            f"Invalid simulation checksums in {folder}",
        )
    require(manifest["cached"] == 0, "Replay used cached datasets")
    total = 0
    for name, keys, metrics in [
        ("datasets", ["setting", "repeat", "n", "rho", "interaction", "refits"], METRICS),
        (
            "settings",
            ["setting", "n", "rho", "interaction", "completed"],
            [m + s for m in METRICS for s in STATISTICS],
        ),
    ]:
        frames = [csv(folder / (name + ".csv")) for folder in (reference, fresh)]
        runtime = ["seconds" + s for s in (STATISTICS if name == "settings" else ("",))]
        require(set(frames[0]) == set(keys + metrics + runtime), f"Unexpected {name} columns")
        total += compare_frame(name, *frames, keys, metrics, errors)
    require(total == 39936, "Incomplete simulation comparison")
    return total


def verify_manifest(folder, inputs):
    manifest = read(folder / "manifest.json")
    for field, root, count in [
        ("input", inputs, 18),
        ("output", folder, 23),
        ("source", Path("src/statxai"), 6),
    ]:
        hashes = manifest[field + "_sha256"]
        require(len(hashes) == count, f"Unexpected {field} count")
        if field == "source" and folder == Path("reports"):
            continue  # Checked against the historical Git revision separately.
        for name, digest in hashes.items():
            require(sha(root / name) == digest, f"Checksum mismatch for {root / name}")
    return manifest


def compare_reports(folder, inputs, errors, *, new_timings):
    reference = Path("reports")
    manifest = verify_manifest(folder, inputs)
    original = read(reference / "manifest.json")
    require(manifest.keys() == original.keys(), "Report manifest schema changed")
    for key in ("backend", "png_dpi"):
        if original[key] != manifest[key]:
            errors.append(
                difference(folder.name, "manifest", key, original[key], manifest[key])
            )
    expected, actual = original["output_sha256"], manifest["output_sha256"]
    require(expected.keys() == actual.keys(), "Report inventory changed")
    changed = [name for name in expected if expected[name] != actual[name]]
    total = 0
    for name, keys in TABLE_KEYS.items():
        frames = [csv(root / "tables" / (name + ".csv")) for root in (reference, folder)]
        if name == "rank_correlations":
            for frame in frames:
                frame.rename(columns={"Unnamed: 0": "row"}, inplace=True)
            columns = ["row", *LABELS]
        else:
            columns = COLUMNS[name]
        require(list(frames[0]) == columns, f"Unexpected schema for {name}")
        metrics = [c for c in columns if c not in keys and c not in TIMINGS]
        total += compare_frame(f"{folder.name}/{name}", *frames, keys, metrics, errors)
        if name == "biomedical" and not new_timings:
            compare_frame("archived timings", *frames, keys, sorted(TIMINGS), errors)
    require(total == 8793, "Incomplete reporting comparison")
    return {
        "scientific_values": total,
        "different_bytes": changed,
        "seconds": manifest["seconds"],
    }


def historical_sources(archive):
    meta = read(archive)
    revision = meta.get("git_commit")
    if not revision:
        return "No recorded revision"
    if subprocess.run(["git", "cat-file", "-e", revision], capture_output=True).returncode:
        return f"Revision {revision} unavailable"
    for name, expected in meta["source_sha256"].items():
        data = subprocess.check_output(["git", "show", f"{revision}:src/statxai/{name}"])
        require(
            hashlib.sha256(data).hexdigest() == expected,
            f"Source mismatch at {revision} for {name}",
        )
    return {"revision": revision, "verified": len(meta["source_sha256"])}


def compare(output):
    historical = Path("results")
    fresh = output / "results"
    errors = []
    report = verify_manifest(Path("reports"), historical)
    biomedical = read(historical / "biomedical/run.json")
    provenance = {"reports": historical_sources(Path("reports/manifest.json"))}
    runtimes = {}
    for name in report["input_sha256"]:
        if not name.endswith(".json"):
            continue
        left, right = read(historical / name), read(fresh / name)
        if name.endswith("/run.json"):
            provenance[name] = historical_sources(historical / name)
            runtimes[name] = right["seconds"]
        elif isinstance(left, dict):
            require(
                left["source_sha256"] == biomedical["source_sha256"],
                f"Biomedical source mismatch for {name}",
            )
        if isinstance(right, dict):
            for file, digest in right["source_sha256"].items():
                require(
                    sha(Path("src/statxai") / file) == digest,
                    f"Fresh source mismatch for {file}",
                )
        field = "pairs" if name.endswith("_pairs.json") else ""
        errors.extend(compare_json(name, left, right, field=field))
    checks = {
        "provenance": provenance,
        "experiment_seconds": runtimes,
        "simulation_values": compare_simulation(
            historical / "simulation", fresh / "simulation", errors
        ),
        "aggregation_max_absolute": {
            str(root): check_aggregation(root / "simulation", errors)
            for root in (historical, fresh)
        },
        "archive_reports": compare_reports(
            output / "archive-reports", historical, errors, new_timings=False
        ),
        "fresh_reports": compare_reports(
            output / "fresh-reports", fresh, errors, new_timings=True
        ),
        "differences": errors,
    }
    return checks


def replay(output):
    for protected in ("results", "reports"):
        require(
            not output.resolve().is_relative_to(Path(protected).resolve()),
            "Use a fresh scratch directory",
        )
    output.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".cache/matplotlib"))
    env.setdefault("XDG_CACHE_HOME", str(Path.cwd() / ".cache"))
    if sys.platform == "darwin":
        libs = Path(sysconfig.get_path("platlib")) / "sklearn/.dylibs"
        if (libs / "libomp.dylib").exists():
            env.setdefault("DYLD_FALLBACK_LIBRARY_PATH", str(libs))
    fresh = output / "results"
    for name in ("pilot", "biomedical", "simulation", "analytical"):
        config = "simulation_full" if name == "simulation" else name
        subprocess.run(
            [sys.executable, "-m", "statxai.cli", name, f"configs/{config}.yaml", fresh / name],
            check=True,
            env=env,
        )
    for inputs, dest in [("results", "archive-reports"), (fresh, "fresh-reports")]:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "statxai.visualization",
                "--results",
                inputs,
                "--output",
                output / dest,
            ],
            env=env,
            check=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New scratch directory for the full replay")
    output = parser.parse_args().output
    start = perf_counter()
    replay(output)
    checks = compare(output)
    checks["elapsed_seconds"] = perf_counter() - start
    summary = json.dumps(checks, indent=2, allow_nan=False)
    (output / "comparison.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)
    if checks["differences"]:
        raise SystemExit("Scientific regression differences detected")


if __name__ == "__main__":
    main()
