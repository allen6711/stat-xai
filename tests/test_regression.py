"""Small mutations exercise the replay comparator without rerunning the study."""

import json
import sys
from copy import deepcopy

import pandas as pd
import pytest

from statxai import regression
from statxai.regression import classify, compare_frame, compare_json, difference, replay


def test_scientific_differences_keep_identity_and_magnitude():
    row = {"replicate": 7, "methods": {"sage": {"values": [-0.5, 0.0], "seconds": 1.0}}}
    original = {"git_commit": "old", "records": [row], "config": {"model_seed": 42}}
    changed = deepcopy(original)
    changed["git_commit"] = "new"
    scores = changed["records"][0]["methods"]["sage"]
    scores["seconds"] = 3.0
    assert not list(compare_json("original_forest", original, changed))
    scores["values"] = [-0.25, 0.5]
    changed["config"]["model_seed"] = 43
    errors = list(compare_json("original_forest", original, changed))
    assert [e["field"] for e in errors] == [
        "config.model_seed",
        "methods.sage.values[0]",
        "methods.sage.values[1]",
    ]
    assert errors[1] == dict(
        experiment="original_forest",
        record="records[replicate=7]",
        field="methods.sage.values[0]",
        expected=-0.5,
        observed=-0.25,
        absolute=0.25,
        relative=0.5,
    )
    assert errors[2]["relative"] is None
    changed["records"].append(row)
    with pytest.raises(ValueError, match="Duplicate"):
        list(compare_json("original_forest", original, changed))


def test_matches_by_key_even_when_order_changes():
    expected = pd.DataFrame(
        {"setting": [0, 1], "repeat": [0, 0], "auroc": [0.6, 0.8], "seconds": [2.0, 3.0]}
    )
    changed = expected.iloc[::-1].copy()
    changed["seconds"] = 1.0
    changed.loc[0, "auroc"] = 0.61
    errors = []
    keys = ["setting", "repeat"]
    assert compare_frame("datasets", expected, changed, keys, ["auroc"], errors) == 2
    assert [r["field"] for r in errors] == ["row keys", "auroc"]
    assert errors[1]["record"] == "(0, 0)" and errors[1]["absolute"] == pytest.approx(0.01)
    with pytest.raises(ValueError, match="Duplicate"):
        compare_frame("datasets", expected, pd.concat([changed, changed]), keys, ["auroc"], [])


def test_replay_requires_a_fresh_unprotected_root(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("reports", "results"):
        with pytest.raises(ValueError, match="scratch"):
            replay(tmp_path / name / "child")
    with pytest.raises(FileExistsError):
        replay(tmp_path)


def test_portable_roundoff_is_scoped_to_continuous_quantities():
    name = "biomedical/injected_logistic.json"
    record = "records[replicate=18]"
    field = "methods.shapley.values[2]"
    allowed = [
        difference(name, record, field, 0.0, 1e-12),
        difference(name, record, "coefficients[14]", -46.8348749521994, -46.8348749522227),
        difference(
            "biomedical/original_pairs.json", "pairs[left=a, right=b]", "r", 0.9, 0.9 + 1e-15
        ),
        difference(
            "fresh-reports/features",
            "('original', 'logistic', 'sage', 'a')",
            "mean",
            0.3,
            0.3 + 1e-13,
        ),
    ]
    rejected = [
        difference(name, record, field, 0.0, 1.001e-12),
        difference(name, record, "methods.shapley.spearman", 0.2, 0.2 + 1e-15),
        difference(name, record, "methods.shapley.exact_5", 1, 0),
        difference(name, record, "coefficients[14]", -46.0, -46.01),
        difference(name, record, "train_indices[0]", 12, 13),
        difference(name, "run", "donor_indices[0]", 12, 13),
        difference(name, "run", "config.model_seed", 42, 43),
        difference("biomedical/injected_forest.json", record, field, 0.0, 1e-16),
        difference("datasets", "(1, 0)", "proxy", 0.0, 1e-16),
        difference(name, record, "new_metric", 0.0, 1e-16),
    ]
    errors = allowed + rejected
    assert classify(errors, "strict")["differences"] == errors
    report = classify(errors, "portable")
    assert report["differences"] == rejected and report["tolerated"] == allowed
    assert report["tolerance_matches"] == len(allowed)


def test_nonfinite_values_cannot_match_or_set_a_roundoff_limit():
    name = "biomedical/original_logistic.json"
    for x, y in [(float("inf"), 1.0), (1.0, float("-inf")), (float("nan"), 1.0)]:
        item = difference(name, "records[replicate=0]", "intercept", x, y)
        assert not regression.within_roundoff(item)
    with pytest.raises(ValueError, match="Nonfinite"):
        list(compare_json(name, float("inf"), float("inf")))
    frame = pd.DataFrame({"setting": [1], "auroc": [float("inf")]})
    with pytest.raises(ValueError, match="Nonfinite"):
        compare_frame("datasets", frame, frame, ["setting"], ["auroc"], [])


@pytest.mark.parametrize(("index", "changed_sets"), [(-1, [5]), (-2, [])])
def test_portable_cli_rejects_tie_changes_within_score_tolerance(
    index, changed_sets, tmp_path, monkeypatch
):
    audit = {"exact_json_fields": 0, "ranking_changes": []}
    sample = {
        "records": [
            {"replicate": 1, "methods": {"sage": {"values": [6.0, 5.0, 4.0, 3.0, 2.0, 2.0]}}}
        ]
    }
    changed = deepcopy(sample)
    changed["records"][0]["methods"]["sage"]["values"][index] += 1e-13
    errors = list(
        compare_json("biomedical/original_logistic.json", sample, changed, audit=audit)
    )
    monkeypatch.setattr(sys, "argv", ["regression", str(tmp_path), "--comparison", "portable"])
    monkeypatch.setattr(regression, "replay", lambda output: None)
    monkeypatch.setattr(
        regression, "compare", lambda output, mode: audit | classify(errors, mode)
    )
    with pytest.raises(SystemExit, match="Scientific regression differences"):
        regression.main()
    report = json.loads((tmp_path / "comparison.json").read_text())
    assert report["tolerated"] == errors and not report["differences"]
    assert report["tolerance_matches"] == 1
    assert report["exact_json_fields"] == 6
    assert report["ranking_changes"][0]["changed_top_k"] == changed_sets
