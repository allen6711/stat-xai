"""Check archived inputs, scientific plot coordinates and publication safeguards."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from itertools import combinations, product
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from scipy.stats import spearmanr

from statxai import visualization as viz
from statxai.report_data import build_tables, load_archives

ROOT = Path(__file__).parents[1]
RESULTS = ROOT / "results"
MODELS = ("logistic", "forest", "xgboost")
METHODS = ("shapley", "permutation", "sage")
CONDITIONS = ("original", "subsample", "injected")
FIGURES = "discrimination importance frequency rank_matrix proxy sample_size analytical runtime".split()
FEATURE_FIELDS = (
    "feature frequency_10 frequency_3 frequency_5 mean method n q025 q975 reference sd"
)
SCHEMAS = {
    "pilot": (30, FEATURE_FIELDS),
    "features": (819, "model condition " + FEATURE_FIELDS),
    "biomedical": (
        27,
        "model condition method n refits auroc auroc_sd log_loss fit_predict_seconds "
        "exact_10 exact_3 exact_5 jaccard_10 jaccard_3 jaccard_5 kendall seconds spearman",
    ),
    "fixed_fit": (
        30,
        "model condition exact_10 exact_3 exact_5 jaccard_10 jaccard_3 jaccard_5 "
        "kendall method seed spearman",
    ),
    "method_pairs": (
        27,
        "model condition exact_10 exact_3 exact_5 first jaccard_10 jaccard_3 "
        "jaccard_5 kendall second spearman",
    ),
    "simulation": (
        24,
        "n rho interaction completed auroc auroc_mcse spearman spearman_mcse "
        "jaccard_5 jaccard_5_mcse proxy proxy_mcse noise noise_mcse",
    ),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def archives():
    return load_archives(RESULTS)


@pytest.fixture(scope="module")
def tables(archives):
    return build_tables(*archives[:3])


@pytest.fixture(autouse=True)
def close_plots():
    yield
    viz.plt.close("all")


def test_archive_inventory(archives):
    pilot, runs, settings, analytical, hashes = archives
    assert len(hashes) == 18 and all(digest(RESULTS / k) == v for k, v in hashes.items())
    assert len(pilot["records"]) == 101
    assert len(runs) == 9 and sum(len(r["records"]) for r in runs) == 189
    assert sum(len(row["methods"]) for r in runs for row in r["records"]) == 567
    assert sum(len(r.get("fixed_fit", [])) for r in runs) == 30
    assert settings.completed.sum() == 2400
    assert len(analytical) == 7


@pytest.mark.parametrize(
    ("name", "field", "invalid"),
    [
        ("pilot/run", "completed", 99),
        ("pilot/run", "records.1.replicate", 0),
        ("pilot/run", "records.2.methods.shapley.values.3", float("nan")),
        ("pilot/run", "features.0.mean", 0.0),
        ("biomedical/run", "files.1", "../bad.json"),
        ("biomedical/original_logistic", "names.0", "texture error"),
        ("biomedical/original_logistic", "fixed_fit.0.seed", 901),
        ("biomedical/original_logistic", "features.0.model", "wrong"),
        ("biomedical/original_logistic", "summary.shapley.exact_5.matches", 999),
        ("biomedical/original_logistic", "donor_indices.0", -1),
        ("biomedical/original_logistic", "records.1.train_indices.0", 517),
        ("biomedical/original_logistic", "model", "forest"),
        ("biomedical/original_logistic", "method_pairs.0.first", "other"),
        ("biomedical/original_pairs", "0.r", None),
        ("simulation/run", "refits", 23999),
        ("analytical/run", "rows.0.theory", 0.0),
        ("analytical/run", "config.draws", 1000),
    ],
)
def test_malformed_archive_rejected_before_publication(tmp_path, name, field, invalid):
    root = tmp_path / "results"
    shutil.copytree(RESULTS, root)
    path = root / (name + ".json")
    data = json.loads(path.read_bytes())
    *steps, last = [int(k) if k.isdigit() else k for k in field.split(".")]
    row = data
    for key in steps:
        row = row[key]
    row[last] = invalid
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        viz.generate(root, tmp_path / "reports")
    assert not (tmp_path / "reports").exists()


def test_missing_file_and_simulation_checksum(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_archives(tmp_path)
    root = tmp_path / "results"
    shutil.copytree(RESULTS, root)
    with (root / "simulation/settings.csv").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="checksum"):
        load_archives(root)


def test_table_schemas_and_order(tables):
    assert set(tables) == set(SCHEMAS) | {"rank_correlations"}
    for name, (size, columns) in SCHEMAS.items():
        frame = tables[name]
        assert list(frame) == columns.split() and len(frame) == size
        assert not frame.isna().any().any()
    assert tables["pilot"].reference.is_monotonic_decreasing
    assert list(
        tables["biomedical"][["condition", "model", "method"]].itertuples(
            index=False, name=None
        )
    ) == list(product(CONDITIONS, MODELS, METHODS))
    controls = tables["fixed_fit"]
    assert set(controls.condition) == {"original"}
    assert list(zip(controls.model, controls.method, controls.seed, strict=True)) == list(
        product(MODELS, METHODS[1:], range(902, 907))
    )
    pairs = tables["method_pairs"]
    assert (
        list(zip(pairs["first"], pairs["second"], strict=True))
        == list(combinations(METHODS, 2)) * 9
    )
    expected = pd.read_csv(RESULTS / "simulation/settings.csv", float_precision="round_trip")
    pd.testing.assert_frame_equal(
        tables["simulation"], expected[list(tables["simulation"])], check_exact=True
    )


def test_refit_statistics_preserve_signed_scores(archives, tables):
    summary = tables["biomedical"].set_index(["condition", "model", "method"])
    features = tables["features"]
    for run in archives[1]:
        reference, *refits = run["records"]
        for method in METHODS:
            row = summary.loc[run["condition"], run["model"], method]
            assert row.refits == len(refits)
            for metric in ["auroc", "log_loss", "fit_predict_seconds"]:
                assert row[metric] == pytest.approx(np.mean([r[metric] for r in refits]))
            assert row.auroc_sd == pytest.approx(np.std([r["auroc"] for r in refits], ddof=1))
            for metric in ["spearman", "jaccard_5", "exact_5", "seconds"]:
                assert row[metric] == pytest.approx(
                    np.mean([r["methods"][method][metric] for r in refits])
                )
            subset = features[
                (features.condition == run["condition"])
                & (features.model == run["model"])
                & (features.method == method)
            ]
            assert subset.feature.tolist() == run["names"]
            np.testing.assert_array_equal(
                subset.reference, reference["methods"][method]["values"]
            )
    for method in ("permutation", "sage"):
        assert (features[features.method == method].reference < 0).any()


def test_discrimination_coordinates_and_ids(archives):
    pilot = archives[0]
    points = viz.discrimination_data(pilot)
    examples = viz.tied_examples(points.sample(frac=1, random_state=7).reset_index(drop=True))
    assert examples.replicate.tolist() == [19, 9]
    assert examples.shared.tolist() == [1, 5]
    assert examples.auroc.nunique() == 1
    expected = [
        [r["auroc"], r["methods"]["shapley"]["spearman"], r["methods"]["shapley"]["jaccard_5"]]
        for r in pilot["records"][1:]
    ]
    ax = viz.plot_discrimination(points).axes[0]
    scatter = ax.collections[0]
    assert len(points) == 100
    np.testing.assert_array_equal(scatter.get_offsets(), np.array(expected)[:, :2])
    np.testing.assert_array_equal(scatter.get_array(), np.array(expected)[:, 2])
    assert [text.xy for text in ax.texts] == [
        (r.auroc, r.spearman) for r in examples.itertuples()
    ]
    altered = points.assign(replicate=points.replicate + 200)
    assert viz.tied_examples(altered).replicate.tolist() == [219, 209]


def test_pilot_points_percentiles_and_frequencies(archives, tables):
    pilot = archives[0]
    raw = np.array([r["methods"]["shapley"]["values"] for r in pilot["records"]])
    order = np.argsort(-raw[0], kind="stable")
    refits = raw[1:, order[:12]]
    ax = viz.plot_importance(tables["pilot"]).axes[0]
    bars, means, reference = ax.collections
    np.testing.assert_allclose(
        np.array(bars.get_segments())[:, :, 0], np.quantile(refits, [0.025, 0.975], axis=0).T
    )
    np.testing.assert_allclose(means.get_offsets()[:, 0], refits.mean(axis=0))
    np.testing.assert_array_equal(reference.get_offsets()[:, 0], raw[0, order[:12]])
    assert [t.get_text() for t in ax.get_yticklabels()] == [
        pilot["names"][i] for i in order[:12]
    ]
    counts = np.bincount(np.argsort(-raw[1:], kind="stable")[:, :5].ravel(), minlength=30)
    selected = order[np.argsort(-counts[order], kind="stable")[:12]]
    ax = viz.plot_frequency(tables["pilot"]).axes[0]
    np.testing.assert_array_equal([p.get_width() for p in ax.patches], counts[selected] / 100)
    assert [t.get_text() for t in ax.get_yticklabels()] == [pilot["names"][i] for i in selected]
    np.testing.assert_array_equal(
        viz.selection_data(tables["pilot"]).in_reference, np.isin(selected, order[:5])
    )


def test_feature_ties_keep_original_then_reference_order(archives):
    pilot, runs, settings = archives[:3]
    tied = [dict(row, reference=1.0, frequency_5=0.1) for row in pilot["features"]]
    tied[-1]["reference"] = 2.0
    table = build_tables(dict(pilot, features=tied), runs, settings)["pilot"]
    assert viz.selection_data(table).feature.tolist() == [
        pilot["names"][-1],
        *pilot["names"][:11],
    ]


def test_all_rank_matrix_cells(archives, tables):
    matrix = tables["rank_correlations"]
    labels = [
        f"{model} · {method}"
        for model, method in product(
            ["Logistic", "Forest", "XGBoost"], ["Shapley", "Permutation", "Marginal SAGE"]
        )
    ]
    assert list(matrix) == list(matrix.index) == labels
    vectors = [
        r["records"][0]["methods"][m]["values"]
        for r in archives[1]
        if r["condition"] == "original"
        for m in METHODS
    ]
    expected = spearmanr(np.array(vectors), axis=1).statistic
    np.testing.assert_allclose(matrix, expected, rtol=0, atol=1e-15)
    np.testing.assert_array_equal(matrix, matrix.T)
    np.testing.assert_array_equal(np.diag(matrix), np.ones(9))
    ax = viz.plot_rank_matrix(matrix).axes[0]
    np.testing.assert_array_equal(ax.collections[0].get_array(), matrix)
    assert [t.get_text() for t in ax.texts] == [f"{v:.2f}" for v in matrix.to_numpy().ravel()]


@pytest.mark.parametrize(
    ("metric", "x", "group"), [("proxy", "rho", "n"), ("spearman", "n", "rho")]
)
def test_simulation_points_and_mcse(tables, metric, x, group):
    source = pd.read_csv(RESULTS / "simulation/settings.csv", float_precision="round_trip")
    axes = viz.plot_simulation(tables["simulation"], metric).axes
    assert axes[0].get_ylim() == axes[1].get_ylim()
    total = 0
    for active, ax in zip([False, True], axes, strict=True):
        groups = source[source.interaction == active].groupby(group)
        for (_, data), series in zip(groups, ax.containers, strict=True):
            rows = data.sort_values(x)
            line, _, bars = series.lines
            np.testing.assert_array_equal(line.get_xdata(), rows[x])
            np.testing.assert_array_equal(line.get_ydata(), rows[metric])
            error = 2 * rows[metric + "_mcse"]
            np.testing.assert_allclose(
                np.array(bars[0].get_segments())[:, :, 1],
                np.column_stack([rows[metric] - error, rows[metric] + error]),
            )
            total += len(rows)
    assert total == 24


def test_analytical_plot(archives):
    rows = pd.DataFrame(json.loads((RESULTS / "analytical/run.json").read_bytes())["rows"])
    theory, estimate, zero = viz.plot_analytical(archives[3]).axes[0].lines
    for line, key in zip(
        [theory, estimate, zero], ["theory", "conditional", "interventional"], strict=True
    ):
        np.testing.assert_array_equal(line.get_xdata(), rows.rho)
        np.testing.assert_array_equal(line.get_ydata(), rows[key])
    np.testing.assert_allclose(theory.get_ydata(), abs(rows.rho) / np.sqrt(2 * np.pi))
    np.testing.assert_array_equal(zero.get_ydata(), np.zeros(7))


def test_runtime_in_milliseconds(archives, tables):
    data = viz.runtime_data(tables["biomedical"])
    ax = viz.plot_runtime(data).axes[0]
    assert ax.get_xscale() == "log"
    for method, points in zip(METHODS, ax.collections, strict=True):
        seconds = [
            r["summary"][method]["seconds"]["mean"]
            for r in archives[1]
            if r["condition"] == "original"
        ]
        np.testing.assert_array_equal(points.get_offsets()[:, 0], np.array(seconds) * 1000)
    for bad in (0.0, -1.0, np.nan, np.inf):
        invalid = tables["biomedical"].copy()
        invalid.loc[0, "seconds"] = bad
        with pytest.raises(ValueError, match="positive"):
            viz.runtime_data(invalid)


@pytest.fixture(scope="module")
def published(tmp_path_factory, archives):
    output = tmp_path_factory.mktemp("reports") / "generated"
    env = os.environ.copy()
    for name in ("DISPLAY", "MPLBACKEND", "DYLD_FALLBACK_LIBRARY_PATH"):
        env.pop(name, None)
    subprocess.run(
        [
            sys.executable,
            "-W",
            "error",
            "-m",
            "statxai.visualization",
            "--results",
            str(RESULTS),
            "--output",
            str(output),
        ],
        env=env,
        cwd=ROOT,
        check=True,
    )
    assert archives[-1] == {name: digest(RESULTS / name) for name in archives[-1]}
    return output


def test_headless_no_model_libraries():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, statxai.visualization; "
            "assert not {'shap','xgboost','sklearn'}.intersection(sys.modules)",
        ],
        check=True,
    )


def test_publication_manifest_and_outputs(published, tables, archives):
    info = json.loads((published / "manifest.json").read_bytes())
    assert info["backend"].lower() == "agg" and info["png_dpi"] >= 240
    assert info["input_sha256"] == archives[-1]
    assert info["python"] and info["platform"] and info["seconds"] > 0
    assert {"git_commit", "git_dirty", "started_at_utc"} <= info.keys()
    assert {"matplotlib", "numpy", "pandas", "scipy"} <= info["packages"].keys()
    assert {"visualization.py", "report_data.py"} <= info["source_sha256"].keys()
    for name, value in info["source_sha256"].items():
        assert value == digest(ROOT / "src/statxai" / name)
    expected = {f"figures/{name}.{ext}" for name in FIGURES for ext in ["png", "svg"]}
    expected.update(f"tables/{name}.csv" for name in tables)
    assert set(info["output_sha256"]) == expected and len(expected) == 23
    for path, checksum in info["output_sha256"].items():
        assert (published / path).stat().st_size > 0 and digest(published / path) == checksum
    for name, table in tables.items():
        csv = pd.read_csv(
            published / f"tables/{name}.csv",
            index_col=0 if name == "rank_correlations" else None,
            float_precision="round_trip",
        )
        pd.testing.assert_frame_equal(csv, table, check_exact=True)
    for name in FIGURES:
        with Image.open(published / f"figures/{name}.png") as image:
            assert image.format == "PNG" and min(image.info["dpi"]) >= 239.99
            image.verify()
        svg = ElementTree.parse(published / f"figures/{name}.svg").getroot()
        assert svg.find(".//{*}path") is not None
        assert svg.find(".//{*}image") is None and svg.find(".//{*}date") is None
        ids = {node.get("id") for node in svg.iter() if node.get("id")}
        for use in svg.findall(".//{*}use"):
            target = use.attrib["{http://www.w3.org/1999/xlink}href"][1:]
            assert target in ids
            if target.startswith("DejaVuSans"):
                assert not use.get("transform", "").startswith("translate(")


def test_safe_regeneration(tmp_path, published):
    copy = tmp_path / "reports"
    shutil.copytree(published, copy)
    note = copy / "notes.txt"
    note.write_text("preserve")
    original = digest(copy / "manifest.json")
    with pytest.raises(FileExistsError):
        viz.generate(RESULTS, copy)
    assert digest(copy / "manifest.json") == original
    info = viz.generate(RESULTS, copy, replace=True)
    assert not viz.plt.get_fignums()
    assert note.read_text() == "preserve"
    assert (
        info["input_sha256"]
        == json.loads((published / "manifest.json").read_bytes())["input_sha256"]
    )
    (copy / "tables/pilot.csv").write_text("user edit")
    with pytest.raises(ValueError, match="modified"):
        viz.generate(RESULTS, copy, replace=True)
    assert (copy / "tables/pilot.csv").read_text() == "user edit"


def test_reject_unsafe_destinations(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    for output in (inputs, inputs / "tables", tmp_path):
        with pytest.raises(ValueError, match="separate"):
            viz.generate(inputs, output, replace=True)
    output = tmp_path / "reports"
    output.mkdir()
    (output / "tables").symlink_to(inputs, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        viz.generate(inputs, output, replace=True)
    assert not list(inputs.iterdir())


def test_symlinked_output_and_non_mapping_manifest(tmp_path):
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        viz.generate(RESULTS, alias)
    manifest = tmp_path / "manifest.json"
    manifest.write_text("[]")
    with pytest.raises(ValueError, match="manifest"):
        viz.generate(RESULTS, tmp_path, replace=True)


def report_copy(tmp_path, published):
    output, stage = tmp_path / "reports", tmp_path / "stage"
    for folder in (output, stage):
        shutil.copytree(published, folder)
    previous = json.loads((output / "manifest.json").read_bytes())["output_sha256"]
    (stage / "figures/analytical.png").write_bytes(b"replacement")
    hashes = {name: digest(stage / name) for name in previous}
    (stage / "manifest.json").write_text(json.dumps({"output_sha256": hashes}))
    return output, stage, previous, hashes


def test_failed_replacement_rolls_back_and_excludes_second_writer(
    tmp_path, published, monkeypatch
):
    output, stage, previous, hashes = report_copy(tmp_path, published)
    original = Path.replace

    def fail(source, target):
        if source == stage / "figures/analytical.svg":
            with pytest.raises(FileExistsError):
                viz._publish(stage, output, previous, hashes)
            raise PermissionError("controlled replacement failure")
        return original(source, target)

    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(PermissionError, match="controlled"):
        viz._publish(stage, output, previous, hashes)
    assert not (output / ".statxai-publish").exists()
    assert digest(output / "manifest.json") == digest(published / "manifest.json")
    assert all(digest(output / k) == v for k, v in previous.items())


def test_process_exit_leaves_complete_previous_generation(tmp_path, published):
    output, stage, previous, _ = report_copy(tmp_path, published)
    program = """
import json,os,sys
from pathlib import Path
from statxai.visualization import _publish
stage,output=map(Path,sys.argv[1:])
def hashes(root):
    return json.loads((root/'manifest.json').read_bytes())['output_sha256']
replace=Path.replace
def stop(source,target):
    replace(source,target)
    os._exit(73)
Path.replace=stop
_publish(stage,output,hashes(output),hashes(stage))
"""
    result = subprocess.run([sys.executable, "-c", program, stage, output], check=False)
    assert result.returncode == 73
    assert not (output / "manifest.json").exists()
    backup = output / ".statxai-publish"
    assert digest(backup / "manifest.json") == digest(published / "manifest.json")
    assert all(digest(backup / k) == v for k, v in previous.items())
    assert (output / "figures/analytical.png").read_bytes() == b"replacement"
