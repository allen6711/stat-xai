import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from statxai.io import load_config
from statxai.metrics import compare_rankings
from statxai.validation import validate_config

CONFIG = Path(__file__).parents[1] / "configs/attribution.yaml"


@pytest.mark.parametrize(
    "field,value",
    [
        ("methods", []),
        ("methods", ["shapley", "unsupported"]),
        ("methods", ["sage", "sage"]),
        ("models", {"unknown": {}}),
        ("donor_seed", None),
        ("attribution_seed", -1),
        ("donors", 0),
        ("donors", 101),
        ("permutations", 0),
        ("orders", -1),
        ("background", "refit"),
    ],
)
def test_invalid_methods_config(field, value):
    config = load_config(CONFIG)
    with pytest.raises(ValueError):
        validate_config({**config, field: value})


@pytest.mark.parametrize(
    "field", ["orders", "permutations", "attribution_seed", "donor_seed", "donors"]
)
def test_missing_attribution_settings(field):
    config = load_config(CONFIG)
    del config[field]
    with pytest.raises(ValueError, match=field):
        validate_config(config)


@pytest.mark.parametrize(
    "name,field,value",
    [
        ("forest", "n_estimators", 0),
        ("forest", "min_samples_leaf", True),
        ("forest", "max_features", "invalid"),
        ("xgboost", "max_depth", -1),
        ("xgboost", "colsample_bytree", 1.5),
        ("xgboost", "learning_rate", float("nan")),
        ("xgboost", "tree_method", "unknown"),
    ],
)
def test_invalid_tree_settings(name, field, value):
    config = load_config(CONFIG)
    config["models"][name][field] = value
    with pytest.raises(ValueError, match=field):
        validate_config(config)


def test_paired_methods_cli(tmp_path, scientific_environment):
    config = load_config(CONFIG)
    for name in ("forest", "xgboost"):
        config["models"][name]["n_estimators"] = 4
    config["refits"] = 1
    path = tmp_path / "methods.yaml"
    path.write_text(yaml.safe_dump(config))
    subprocess.run(
        [sys.executable, "-m", "statxai.cli", "methods", str(path), str(tmp_path)], check=True
    )
    results = json.loads((tmp_path / "run.json").read_text())
    assert {"shap", "xgboost"} <= results["packages"].keys()
    runs = results["models"]
    assert runs.keys() == config["models"].keys()
    reference = runs["logistic"]
    assert set(reference["donor_indices"]) <= set(reference["records"][0]["train_indices"])
    for run in runs.values():
        assert run["eval_indices"] == reference["eval_indices"]
        assert run["donor_indices"] == reference["donor_indices"]
        assert run["completed"] == 1
        assert len(run["features"]) == 90
        for row, paired in zip(run["records"], reference["records"], strict=True):
            assert row["train_indices"] == paired["train_indices"]
            methods = row["methods"]
            assert set(methods) == set(config["methods"])
            assert methods["sage"]["efficiency_error"] < 1e-10
            assert len(row["rank_agreement"]) == 3
            assert row["rank_agreement"]["permutation_vs_sage"] == compare_rankings(
                methods["permutation"]["values"], methods["sage"]["values"], config["k"]
            )
            for method, output in methods.items():
                assert len(output["values"]) == 30
                assert np.isfinite(output["values"]).all()
                assert run["summary"][method]["spearman"]["n"] == 1
