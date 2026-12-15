"""Small mutations exercise the replay comparator without rerunning the study."""

from copy import deepcopy

import pandas as pd
import pytest

from statxai.regression import compare_frame, compare_json, replay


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
