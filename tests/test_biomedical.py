import json
import subprocess
import sys
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
import yaml
from sklearn.model_selection import train_test_split

from statxai import bootstrap
from statxai.biomedical import biomedical, correlation_pairs, scenarios
from statxai.datasets import wdbc
from statxai.io import load_config
from statxai.metrics import compare_rankings
from statxai.validation import validate_config

CONFIG = Path(__file__).parents[1] / "configs/biomedical.yaml"


@pytest.fixture
def config():
    return load_config(CONFIG)


@pytest.fixture
def original():
    return wdbc(42, 0.25)


def test_subset_preserves_strata_and_row_identity(original, config):
    samples = scenarios(original, config)
    assert samples["original"] is original
    assert original.x_train.shape == (426, 30)
    assert original.x_eval.shape == (143, 30)
    subset = samples["subsample"]
    indices, _ = train_test_split(
        np.arange(426), stratify=original.y_train, train_size=200, random_state=808
    )
    for field in ("x_train", "y_train", "train_indices"):
        np.testing.assert_array_equal(getattr(subset, field), getattr(original, field)[indices])
    for sample in samples.values():
        assert not set(sample.train_indices) & set(sample.eval_indices)
        np.testing.assert_array_equal(sample.x_eval[:, :30], original.x_eval)
        np.testing.assert_array_equal(sample.eval_indices, original.eval_indices)
        np.testing.assert_array_equal(sample.y_eval, original.y_eval)
        assert sample.feature_names[:30] == original.feature_names


def test_proxy_uses_training_moments_and_one_noise_stream(original, config):
    injected = scenarios(original, config)["injected"]
    assert injected.feature_names == [
        *original.feature_names,
        "artificial proxy of worst radius",
    ]
    np.testing.assert_array_equal(injected.x_train[:, :-1], original.x_train)
    np.testing.assert_array_equal(injected.y_train, original.y_train)
    np.testing.assert_array_equal(injected.train_indices, original.train_indices)
    j = original.feature_names.index("worst radius")
    source = original.x_train[:, j]
    z = (np.r_[source, original.x_eval[:, j]] - source.mean()) / source.std()
    expected = 0.9 * z + np.sqrt(1 - 0.9**2) * np.random.default_rng(303).normal(size=569)
    np.testing.assert_array_equal(
        np.r_[injected.x_train[:, -1], injected.x_eval[:, -1]], expected
    )
    shifted = scenarios(replace(original, x_eval=original.x_eval + 10), config)["injected"]
    np.testing.assert_array_equal(shifted.x_train, injected.x_train)
    np.testing.assert_allclose(shifted.x_eval[:, -1] - injected.x_eval[:, -1], 9 / source.std())


def test_pairs_use_training_only_and_include_negative_correlations(original, config):
    injected = scenarios(original, config)["injected"]
    pairs = correlation_pairs(original)
    assert pairs == [
        p for p in correlation_pairs(injected) if p["right"] in original.feature_names
    ]
    x = np.array([[1, 3, 2], [2, 2, 1], [3, 1, 2]])
    data = replace(original, x_train=x, feature_names=["a", "b", "c"])
    assert correlation_pairs(data) == [{"left": "a", "right": "b", "r": -1.0}]


@pytest.mark.parametrize(
    "field,value",
    [
        ("subsample_size", 0),
        ("subsample_size", True),
        ("subsample_size", 425),
        ("subsample_size", 427),
        ("subsample_seed", -1),
        ("subsample_seed", 2**32),
        ("proxy_seed", False),
        ("proxy_seed", -1),
        ("proxy_rho", 1.01),
        ("proxy_rho", float("nan")),
        ("proxy_rho", float("-inf")),
        ("proxy_source", ""),
        ("proxy_source", "missing"),
        ("check_seeds", []),
        ("check_seeds", [902, 902]),
        ("check_seeds", [901]),
        ("check_seeds", [902, -1]),
        ("check_seeds", [True]),
        ("methods", ["permutation", "sage"]),
    ],
)
def test_invalid_scenario(original, config, field, value):
    with pytest.raises(ValueError):
        scenarios(original, {**config, field: value})


def test_incomplete_settings_and_reduced_donor_limit(config):
    with pytest.raises(ValueError, match="donors"):
        validate_config({**config, "subsample_size": 15})
    del config["check_seeds"]
    with pytest.raises(ValueError, match="check_seeds"):
        validate_config(config)
    with pytest.raises(ValueError, match="subsample_size"):
        validate_config(load_config(CONFIG.with_name("attribution.yaml")), biomedical=True)


def test_constant_source_and_undefined_correlations(original, config):
    original.x_train[:, original.feature_names.index("worst radius")] = 1
    with pytest.raises(ValueError, match="nonconstant"):
        scenarios(original, config)
    with pytest.raises(ValueError, match="Nonfinite"):
        correlation_pairs(original)


def test_controls_reuse_fit_and_donors(monkeypatch, original, config):
    config.update(refits=1, orders=1, permutations=1, donors=3)
    fit_model = bootstrap.fit_model
    sage = bootstrap.marginal_sage
    fitted = []
    calls = []

    def record_fit(*args):
        fitted.append(fit_model(*args))
        return fitted[-1]

    def record_sage(model, x, y, donors, orders, seed):
        calls.append((model, donors, seed))
        return sage(model, x, y, donors, orders, seed)

    monkeypatch.setattr(bootstrap, "fit_model", record_fit)
    monkeypatch.setattr(bootstrap, "marginal_sage", record_sage)
    run = bootstrap.evaluate(original, config, fixed_fit=True)
    assert len(fitted) == 2
    assert [seed for _, _, seed in calls] == [901, 902, 903, 904, 905, 906, 901]
    assert all(model is fitted[0] for model, _, _ in calls[:-1])
    assert calls[-1][0] is fitted[1]
    assert all(donors is calls[0][1] for _, donors, _ in calls)
    assert len(run["fixed_fit"]) == 10
    for row in run["fixed_fit"]:
        reference = run["records"][0]["methods"][row["method"]]["values"]
        assert row["values"] != reference
        assert compare_rankings(reference, row["values"], config["k"]).items() <= row.items()


@pytest.mark.parametrize("existing", ["run.json", "injected_xgboost.json", "unrelated.txt"])
def test_preflight_rejects_partial_and_complete_archives(tmp_path, config, existing):
    path = tmp_path / existing
    path.write_text("preserve")
    with pytest.raises(FileExistsError):
        biomedical(config, tmp_path)
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_text() == "preserve"


def test_failed_fit_does_not_publish_archive(tmp_path, config, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("fit failed")

    monkeypatch.setattr("statxai.biomedical.evaluate", fail)
    with pytest.raises(RuntimeError, match="fit failed"):
        biomedical(config, tmp_path)
    assert not list(tmp_path.iterdir())


def test_biomedical_cli(tmp_path, scientific_environment, config, original):
    config.update(orders=1, permutations=2, donors=4, check_seeds=[902])
    for name in ("forest", "xgboost"):
        config["models"][name]["n_estimators"] = 4
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    output = tmp_path / "archive"
    subprocess.run(
        [
            sys.executable,
            "-W",
            "error",
            "-m",
            "statxai.cli",
            "biomedical",
            str(path),
            str(output),
            "--refits",
            "1",
        ],
        check=True,
    )
    manifest = json.loads((output / "run.json").read_bytes())
    assert manifest["completed"] == manifest["refits"] == 9
    assert manifest["config"] == {**config, "refits": 1}
    assert "biomedical.py" in manifest["source_sha256"]
    assert len(manifest["files"]) == 9 and len(manifest["correlation_files"]) == 3
    assert {file.name for file in output.iterdir()} == {
        "run.json",
        *manifest["files"],
        *manifest["correlation_files"],
    }
    for condition, data in scenarios(original, config).items():
        assert json.loads(
            (output / f"{condition}_pairs.json").read_bytes()
        ) == correlation_pairs(data)
        n = len(data.y_train)
        donors = np.random.default_rng(700).choice(n, 4, replace=False)
        draw = np.random.default_rng(2026).integers(0, n, size=n)
        for model in config["models"]:
            run = json.loads((output / f"{condition}_{model}.json").read_bytes())
            reference, refit = run["records"]
            assert run["condition"] == condition and run["model"] == model
            assert run["eval_indices"] == original.eval_indices.tolist()
            assert reference["train_indices"] == data.train_indices.tolist()
            assert refit["train_indices"] == data.train_indices[draw].tolist()
            assert run["donor_indices"] == data.train_indices[donors].tolist()
            np.testing.assert_array_equal(run["background_mean"], data.x_train.mean(axis=0))
            assert len(run.get("fixed_fit", [])) == (2 if condition == "original" else 0)
            assert run["method_pairs"] == [
                {
                    "first": a,
                    "second": b,
                    **compare_rankings(
                        reference["methods"][a]["values"],
                        reference["methods"][b]["values"],
                        config["k"],
                    ),
                }
                for a, b in combinations(config["methods"], 2)
            ]
            for row in run["records"]:
                assert row["fit_predict_seconds"] >= 0
                for method, result in row["methods"].items():
                    assert result["seconds"] >= 0
                    assert len(result["values"]) == len(data.feature_names)
                    assert run["summary"][method]["jaccard_5"]["n"] == 1
