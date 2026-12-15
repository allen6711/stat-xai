"""Read the completed study design and prepare the seven statistical tables."""

import hashlib
import json
import math
from io import BytesIO
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import compare_rankings, feature_summaries, summarize
from .validation import validate_config

MODELS = {"logistic": "Logistic", "forest": "Forest", "xgboost": "XGBoost"}
METHODS = {"shapley": "Shapley", "permutation": "Permutation", "sage": "Marginal SAGE"}
CONDITIONS = ("original", "subsample", "injected")
KS = (3, 5, 10)
FEATURE = "feature frequency_10 frequency_3 frequency_5 mean method n q025 q975 reference sd"
EXACT = "exact_10 exact_3 exact_5"
OVERLAP = "jaccard_10 jaccard_3 jaccard_5 kendall"
MEASURES = ("auroc", "spearman", "jaccard_5", "proxy", "noise")
COLUMNS = {
    "pilot": FEATURE.split(),
    "biomedical": (
        "model condition method n refits auroc auroc_sd log_loss fit_predict_seconds "
        f"{EXACT} {OVERLAP} seconds spearman"
    ).split(),
    "features": f"model condition {FEATURE}".split(),
    "fixed_fit": f"model condition {EXACT} {OVERLAP} method seed spearman".split(),
    "method_pairs": f"model condition {EXACT} first {OVERLAP} second spearman".split(),
    "simulation": ["n", "rho", "interaction", "completed"]
    + [key for metric in MEASURES for key in (metric, metric + "_mcse")],
}
LABELS = [f"{model} · {method}" for model, method in product(MODELS.values(), METHODS.values())]


def require(valid, message):
    if not valid:
        raise ValueError(message)


def _numbers(values, size, name):
    require(
        len(values) == size
        and all(type(x) in (int, float) and math.isfinite(x) for x in values),
        f"Invalid {name}",
    )


def _check_row(row, expected, name):
    for key, value in expected.items():
        actual = row[key]
        if isinstance(value, float):
            valid = type(actual) in (float, int) and math.isclose(
                actual, value, abs_tol=1e-14, rel_tol=1e-12
            )
        else:
            valid = type(actual) is type(value) and actual == value
        require(valid, f"Inconsistent {name} field {key}")


def _check_fit(run, names, model, condition=None):
    biomedical = condition is not None
    methods = list(METHODS) if biomedical else ["shapley"]
    count = 20 if biomedical else 100
    size = 200 if condition == "subsample" else 426
    _check_row(
        run,
        dict(
            model=model,
            dataset="Wisconsin Diagnostic Breast Cancer",
            names=names,
            completed=count,
            n_train=size,
            n_test=143,
            classes=["malignant", "benign"],
        ),
        "fit",
    )
    _check_row(
        run["config"],
        dict(methods=methods, refits=count, k=list(KS), background="original"),
        "configuration",
    )
    records = run["records"]
    require(
        len(records) == count + 1
        and all(
            type(r["replicate"]) is int and r["replicate"] == i for i, r in enumerate(records)
        ),
        "Invalid reference or refit IDs",
    )
    reference, *refits = records
    train, evaluation = set(reference["train_indices"]), set(run["eval_indices"])
    require(
        len(train) == size
        and len(evaluation) == len(run["eval_indices"]) == 143
        and train.isdisjoint(evaluation)
        and (train | evaluation) <= set(range(569)),
        "Invalid evaluation split",
    )
    _numbers(run["background_mean"], len(names), "background")
    training = np.asarray(reference["train_indices"])
    rng = np.random.default_rng(run["config"]["bootstrap_seed"])
    if biomedical:
        config = run["config"]
        donors = np.random.default_rng(config["donor_seed"]).choice(
            training, config["donors"], replace=False
        )
        require(run["donor_indices"] == donors.tolist(), "Incorrect donor indices")
    prediction = ["auroc", "log_loss"] + (["fit_predict_seconds"] if biomedical else [])
    for record in records:
        ids = record["train_indices"]
        require(len(ids) == size and all(type(i) is int for i in ids), "Invalid training IDs")
        if record["replicate"]:
            require(ids == rng.choice(training, size).tolist(), "Unexpected bootstrap indices")
        require(set(record["methods"]) == set(methods), "Unexpected methods")
        _numbers([record[key] for key in prediction], len(prediction), "prediction metrics")
        require(
            0 <= record["auroc"] <= 1 and record["log_loss"] >= 0, "Invalid prediction metrics"
        )
        for output in record["methods"].values():
            _numbers(output["values"], len(names), "attribution vector")
            if biomedical:
                _numbers([output["seconds"], record["fit_predict_seconds"]], 2, "timings")
                require(
                    output["seconds"] > 0 and record["fit_predict_seconds"] > 0,
                    "Invalid timings",
                )

    # Audit the archived summaries against the refits, then publish the archived values.
    for key in prediction:
        _check_row(run["summary"][key], summarize(r[key] for r in refits), key)
    expected = []
    for method in methods:
        original = reference["methods"][method]["values"]
        rows = [r["methods"][method] for r in refits]
        for row in rows:
            comparison = compare_rankings(original, row["values"], KS)
            require(None not in comparison.values(), "Undefined ranking metric")
            _check_row(row, comparison, method)
        metrics = (EXACT + " " + OVERLAP + " spearman").split()
        if biomedical:
            metrics.append("seconds")
        for key in metrics:
            stats = summarize(r[key] for r in rows)
            if key.startswith("exact_"):
                stats["matches"] = sum(r[key] for r in rows)
            _check_row(run["summary"][method][key], stats, key)
        expected.extend(
            feature_summaries(names, original, [r["values"] for r in rows], KS, method)
        )
    require(len(run["features"]) == len(expected), "Incomplete feature summaries")
    for row, values in zip(run["features"], expected, strict=True):
        require(row.keys() == values.keys(), "Invalid feature summary columns")
        _check_row(row, values, "feature summary")


def _check_controls(run):
    reference = run["records"][0]["methods"]
    pairs = run["method_pairs"]
    require(
        [(r["first"], r["second"]) for r in pairs] == list(combinations(METHODS, 2)),
        "Invalid reference method pairs",
    )
    for row in pairs:
        first = reference[row["first"]]["values"]
        second = reference[row["second"]]["values"]
        _check_row(row, compare_rankings(first, second, KS), "method comparison")
    controls = run.get("fixed_fit", [])
    keys = (
        list(product(("permutation", "sage"), range(902, 907)))
        if run["condition"] == "original"
        else []
    )
    require([(r["method"], r["seed"]) for r in controls] == keys, "Invalid fixed-fit controls")
    for row in controls:
        original = reference[row["method"]]["values"]
        _numbers(row["values"], len(original), "fixed-fit vector")
        _check_row(row, compare_rankings(original, row["values"], KS), "fixed-fit comparison")


def _biomedical(read, pilot):
    manifest = read("biomedical/run.json")
    config = manifest["config"]
    validate_config(config, biomedical=True)
    _check_row(manifest, dict(completed=9, refits=180), "biomedical manifest")
    _check_row(
        config,
        dict(
            check_seeds=list(range(902, 907)), proxy_source="worst radius", subsample_size=200
        ),
        "biomedical design",
    )
    require(set(config["models"]) == set(MODELS), "Unexpected models")
    designs = list(product(CONDITIONS, MODELS))
    require(
        manifest["files"] == [f"{c}_{m}.json" for c, m in designs]
        and manifest["correlation_files"] == [f"{c}_pairs.json" for c in CONDITIONS],
        "Unexpected biomedical files",
    )
    names = {
        c: pilot["names"] + (["artificial proxy of worst radius"] if c == "injected" else [])
        for c in CONDITIONS
    }
    runs = []
    for filename, (condition, model) in zip(manifest["files"], designs, strict=True):
        run = read("biomedical/" + filename)
        _check_row(
            run,
            dict(condition=condition, config=config, eval_indices=pilot["eval_indices"]),
            filename,
        )
        _check_fit(run, names[condition], model, condition)
        _check_controls(run)
        runs.append(run)
    for filename, condition, count in zip(
        manifest["correlation_files"], CONDITIONS, (29, 36, 35), strict=True
    ):
        pairs = read("biomedical/" + filename)
        seen = set()
        for row in pairs:
            pair = frozenset([row["left"], row["right"]])
            require(
                len(pair) == 2
                and pair.issubset(names[condition])
                and type(row["r"]) is float
                and 0.85 <= abs(row["r"]) <= 1,
                f"Invalid correlation in {filename}",
            )
            seen.add(pair)
        require(len(seen) == len(pairs) == count, f"Incomplete correlations in {filename}")
    return runs


def _simulation(read, hashes):
    manifest = read("simulation/run.json")
    config = manifest["config"]
    validate_config(config)
    _check_row(
        manifest,
        dict(
            completed=2400,
            planned=2400,
            settings=24,
            reference_fits=2400,
            model_fits=26400,
            refits=24000,
        ),
        "simulation manifest",
    )
    _check_row(
        config,
        dict(
            sizes=[200, 500, 1000],
            correlations=[0.0, 0.3, 0.6, 0.9],
            interactions=[False, True],
            repetitions=100,
            refits=10,
        ),
        "simulation design",
    )
    datasets = read("simulation/datasets.csv")
    settings = read("simulation/settings.csv")
    require(
        manifest["files"]
        == {name: hashes["simulation/" + name] for name in ("datasets.csv", "settings.csv")},
        "Simulation archive checksum mismatch",
    )
    grid = list(product(config["sizes"], config["correlations"], config["interactions"]))
    for frame, repeats in ((datasets, 100), (settings, 1)):
        require(
            frame["interaction"].dtype == bool
            and np.isfinite(frame.drop(columns="interaction").to_numpy()).all(),
            "Invalid simulation values",
        )
        require(
            frame["setting"].tolist() == np.repeat(np.arange(24), repeats).tolist()
            and list(frame[["n", "rho", "interaction"]].itertuples(index=False, name=None))
            == [key for key in grid for _ in range(repeats)],
            "Invalid simulation grid",
        )
    require(
        datasets["repeat"].tolist() == list(range(100)) * 24
        and (datasets["refits"] == 10).all()
        and (settings["completed"] == 100).all(),
        "Incomplete simulation",
    )
    for metric in MEASURES:
        values = datasets[metric].to_numpy().reshape(24, 100)
        require(
            (settings[metric + "_count"] == 100).all()
            and np.allclose(settings[metric], values.mean(axis=1), rtol=1e-12, atol=1e-14)
            and np.allclose(
                settings[metric + "_mcse"],
                values.std(axis=1, ddof=1) / np.sqrt(config["repetitions"]),
                rtol=1e-12,
                atol=1e-14,
            ),
            f"Invalid dataset-level summary for {metric}",
        )
    return settings[COLUMNS["simulation"]]


def _analytical(run):
    validate_config(run["config"])
    rho = [-0.9, -0.6, -0.3, 0, 0.3, 0.6, 0.9]
    _check_row(run["config"], dict(draws=200000, rho=rho), "analytical design")
    rows = pd.DataFrame(run["rows"])[["rho", "conditional", "theory", "interventional", "mcse"]]
    require(
        run["completed"] == 7
        and rows.rho.tolist() == rho
        and np.isfinite(rows.to_numpy()).all()
        and (rows.interventional == 0).all()
        and (rows[["conditional", "mcse"]] >= 0).all().all()
        and np.allclose(rows.theory, abs(rows.rho) / np.sqrt(2 * np.pi), rtol=1e-14, atol=0),
        "Invalid analytical results",
    )
    return rows


def load_archives(results):
    """Hash the same bytes that are parsed, with paths relative to the results directory."""
    hashes = {}

    def read(name):
        data = (Path(results) / name).read_bytes()
        hashes[name] = hashlib.sha256(data).hexdigest()
        if name.endswith(".csv"):
            return pd.read_csv(BytesIO(data), float_precision="round_trip")
        return json.loads(data)

    try:
        pilot = read("pilot/run.json")
        validate_config(pilot["config"])
        require(set(pilot["config"]["models"]) == {"logistic"}, "Invalid pilot model")
        names = pilot["names"]
        require(
            len(names) == len(set(names)) == 30
            and all(isinstance(n, str) and n for n in names),
            "Invalid pilot features",
        )
        _check_fit(pilot, names, "logistic")
        runs = _biomedical(read, pilot)
        settings = _simulation(read, hashes)
        analytical = _analytical(read("analytical/run.json"))
    except (KeyError, IndexError, TypeError, AttributeError, OverflowError) as error:
        raise ValueError(f"Malformed archive near {next(reversed(hashes))}: {error}") from error
    return pilot, runs, settings, analytical, hashes


def rank_matrix(runs):
    vectors = {}
    for run in runs:
        if run["condition"] == "original":
            for method, name in METHODS.items():
                label = f"{MODELS[run['model']]} · {name}"
                values = run["records"][0]["methods"][method]["values"]
                vectors[label] = pd.Series(values, index=run["names"])
    frame = pd.DataFrame(vectors, columns=LABELS)
    require(
        frame.shape == (30, 9) and frame.notna().all().all(), "Misaligned reference features"
    )
    # Spearman uses average ranks for ties, including tied zero scores.
    matrix = frame.corr(method="spearman")
    require(
        matrix.equals(matrix.T)
        and (np.diag(matrix) == 1).all()
        and (matrix.abs() <= 1).all().all(),
        "Invalid rank correlations",
    )
    return matrix


def build_tables(pilot, runs, settings):
    rows = {
        "pilot": pilot["features"],
        "biomedical": [],
        "features": [],
        "fixed_fit": [],
        "method_pairs": [],
    }
    for run in runs:
        keys = dict(model=run["model"], condition=run["condition"])
        for name in ("features", "fixed_fit", "method_pairs"):
            rows[name].extend({**r, **keys} for r in run.get(name, []))
        summary = run["summary"]
        for method in METHODS:
            rows["biomedical"].append(
                dict(
                    **keys,
                    method=method,
                    n=run["n_train"],
                    refits=run["completed"],
                    auroc=summary["auroc"]["mean"],
                    auroc_sd=summary["auroc"]["sd"],
                    log_loss=summary["log_loss"]["mean"],
                    fit_predict_seconds=summary["fit_predict_seconds"]["mean"],
                    **{metric: stats["mean"] for metric, stats in summary[method].items()},
                )
            )
    tables = {name: pd.DataFrame(data)[COLUMNS[name]] for name, data in rows.items()}
    tables["pilot"] = tables["pilot"].sort_values(
        "reference", ascending=False, kind="stable", ignore_index=True
    )
    tables["rank_correlations"] = rank_matrix(runs)
    tables["simulation"] = settings
    return tables
