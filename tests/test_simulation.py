import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from statxai import simulation
from statxai.bootstrap import evaluate
from statxai.cli import main
from statxai.generator import dataset_seeds, design, generate
from statxai.io import load_config
from statxai.simulation import aggregate, dataset_summary, run_signature, simulate, trial


@pytest.fixture
def config():
    path = Path(__file__).parents[1] / "configs/simulation_smoke.yaml"
    return dict(
        load_config(path), sizes=[80], correlations=[0.6], test_size=60, repetitions=3, refits=2
    )


def checkpoints(output, manifest):
    return output.parent / ".statxai-checkpoints" / output.name / manifest["signature"]


def compare_science(first, second):
    for name in ("datasets.csv", "settings.csv"):
        left, right = (
            pd.read_csv(folder / name, float_precision="round_trip")
            for folder in (first, second)
        )
        assert list(left.columns) == list(right.columns)
        columns = [key for key in left if not key.startswith("seconds")]
        pd.testing.assert_frame_equal(left[columns], right[columns], check_exact=True)


def test_dataset_summary_excludes_reference(config):
    dgp, seed = dataset_seeds(config["seed"], 0, 0)
    data = generate(*design(config)[0], config, np.random.default_rng(dgp))
    run = evaluate(data, config, bootstrap_seed=seed)
    row = dataset_summary(run)
    original, first, second = run["records"]
    vectors = np.array([x["methods"]["shapley"]["values"] for x in run["records"]])
    assert row["reference_auroc"] == original["auroc"]
    assert row["auroc"] == (first["auroc"] + second["auroc"]) / 2
    assert row["auroc_sd"] == pytest.approx(abs(first["auroc"] - second["auroc"]) / np.sqrt(2))
    assert row["signal"] == vectors[0, 0]
    assert row["proxy"] == vectors[0, 3]
    assert row["noise"] == np.mean(vectors[0, 4:])
    assert row["proxy_refit"] == np.mean(vectors[1:, 3])
    assert row["noise_refit"] == np.mean(vectors[1:, 4:])
    for k in (3, 5, 10):
        top = [set(np.argsort(-v, kind="stable")[:k]) for v in vectors]
        assert row[f"exact_{k}"] == sum(s == top[0] for s in top[1:]) / 2


def test_mcse_uses_independent_nonmissing_datasets():
    frame = pd.DataFrame(
        {
            "setting": 0,
            "n": 200,
            "rho": 0.3,
            "interaction": False,
            "repeat": [0, 1, 2],
            "refits": 10,
            "proxy": [1.0, 2.0, 3.0],
            "spearman": [-0.5, None, 0.5],
            "kendall": [None, None, None],
        }
    )
    row = aggregate(frame).iloc[0]
    assert row.completed == row.proxy_count == 3
    assert row.proxy == 2 and row.proxy_sd_across == 1
    assert row.proxy_mcse == pytest.approx(1 / np.sqrt(3))
    assert row.spearman_count == 2
    assert row.spearman_mcse == pytest.approx(0.5)
    assert row.kendall_count == 0 and np.isnan(row.kendall_mcse)
    with pytest.raises(ValueError, match="Duplicate dataset"):
        aggregate(pd.concat([frame, frame.iloc[:1]]))


def test_cli_manifest_and_parallel_equivalence(config, tmp_path):
    serial, parallel = tmp_path / "serial", tmp_path / "parallel"
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    main(["simulation", str(path), str(serial)])
    m = json.loads((serial / "run.json").read_bytes())
    assert {p.name for p in serial.iterdir()} == {"run.json", "settings.csv", "datasets.csv"}
    assert m["planned"] == m["completed"] == m["reference_fits"] == 6
    assert m["settings"] == 2 and m["refits"] == 12 and m["model_fits"] == 18
    assert m["config"] == config and m["cached"] == 0
    assert m["seconds"] > 0 and m["dataset_seconds"] > 0
    assert m["signature"] == run_signature(m)
    assert len(list(checkpoints(serial, m).glob("*.json"))) == 6
    for name in ("datasets.csv", "settings.csv"):
        assert m["files"][name] == hashlib.sha256((serial / name).read_bytes()).hexdigest()
    rows = pd.read_csv(serial / "datasets.csv")
    assert list(zip(rows.setting, rows["repeat"], strict=True)) == [
        (i, j) for i in range(2) for j in range(3)
    ]
    assert rows.shape == (6, 23)
    assert pd.read_csv(serial / "settings.csv").shape == (2, 73)
    simulate({**config, "workers": 2}, parallel)
    compare_science(serial, parallel)
    with pytest.raises(SystemExit):
        main(["simulation", str(path), str(serial), "--refits", "1"])
    assert json.loads((serial / "run.json").read_bytes()) == m


def test_order_independence(config):
    tasks = [(i, r, p) for i, p in enumerate(design(config)) for r in (0, 1)]

    def run(jobs):
        result = {}
        for i, r, p in jobs:
            row = trial(config, i, r, p)
            del row["seconds"]
            result[i, r] = row
        return result

    assert run(tasks) == run(reversed(tasks))


def test_partial_resume_only_runs_missing_tasks(tmp_path, config, monkeypatch):
    baseline, resumed = tmp_path / "baseline", tmp_path / "resumed"
    m = simulate(config, baseline)
    folder = checkpoints(resumed, m)
    folder.mkdir(parents=True)
    for name in ("0-1.json", "1-0.json"):
        shutil.copyfile(checkpoints(baseline, m) / name, folder / name)
    calls = []

    def record(config, i, r, p):
        calls.append((i, r))
        return trial(config, i, r, p)

    monkeypatch.setattr(simulation, "trial", record)
    result = simulate(config, resumed)
    assert result["cached"] == 2
    assert calls == [(0, 0), (0, 2), (1, 1), (1, 2)]
    compare_science(baseline, resumed)
    assert len(list(folder.glob("*.json"))) == 6


def test_parallel_resume_with_cached_first_row(tmp_path, config):
    config["workers"] = 2
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    manifest = simulate(config, full)
    folder = checkpoints(resumed, manifest)
    folder.mkdir(parents=True)
    # Deliberately vary JSON key order in the first returned row.
    saved = json.loads((checkpoints(full, manifest) / "0-0.json").read_bytes())
    saved["row"] = dict(reversed(saved["row"].items()))
    (folder / "0-0.json").write_text(json.dumps(saved))
    result = simulate(config, resumed)
    assert result["cached"] == 1 and result["completed"] == 6
    compare_science(full, resumed)


@pytest.fixture
def saved(tmp_path, config):
    config.update(interactions=[False], repetitions=1)
    source = tmp_path / "complete"
    m = simulate(config, source)
    output = tmp_path / "attempt"
    folder = checkpoints(output, m)
    shutil.copytree(checkpoints(source, m), folder)
    return output, folder / "0-0.json", m


@pytest.mark.parametrize(
    "problem",
    [
        "malformed",
        "schema",
        "digest",
        "signature",
        "duplicate",
        "refits",
        "n",
        "repeat",
        "interaction",
        "setting",
        "rho",
        "proxy",
        "auroc",
    ],
)
def test_corrupt_cache_is_rejected(config, saved, problem):
    output, path, _ = saved
    payload = json.loads(path.read_bytes())
    if problem == "malformed":
        path.write_text("{")
    elif problem == "duplicate":
        shutil.copyfile(path, path.with_name("extra.json"))
    else:
        if problem == "signature":
            payload["signature"] = "wrong"
        elif problem == "digest":
            payload["row"]["proxy"] += 1
        else:
            if problem == "schema":
                del payload["row"]["signal"]
            else:
                payload["row"][problem] = -1
            payload["sha256"] = simulation._digest(payload["row"])
        path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        simulate(config, output)
    assert not output.exists()


def test_signature_boundaries(config, saved):
    output, _, m = saved
    assert run_signature({**m, "started_at_utc": "later", "seconds": 1}) == m["signature"]
    for key in ("packages", "source_sha256", "git_commit", "platform", "python"):
        assert run_signature({**m, key: "changed"}) != m["signature"]
    changed = simulate({**config, "seed": config["seed"] + 1}, output)
    assert changed["signature"] != m["signature"] and changed["cached"] == 0
    assert np.isnan(pd.read_csv(output / "settings.csv").proxy_mcse.iloc[0])


def test_invalid_output_and_failed_csv_validation(config, tmp_path, monkeypatch):
    existing = tmp_path / "datasets.csv"
    existing.write_text("preserve")
    with pytest.raises(FileExistsError):
        simulate(config, tmp_path)
    assert existing.read_text() == "preserve"
    output = tmp_path / "archive"
    config.update(interactions=[False], repetitions=1)
    original = pd.read_csv

    def corrupt(path, **kwargs):
        frame = original(path, **kwargs)
        if path.name == "settings.csv":
            frame.loc[0, "completed"] = 999
        return frame

    monkeypatch.setattr(pd, "read_csv", corrupt)
    with pytest.raises(RuntimeError, match="settings.csv"):
        simulate(config, output)
    assert not output.exists()


def test_one_refit_and_single_class_failure(config, tmp_path):
    config.update(interactions=[False], refits=1, repetitions=1)
    simulate(config, tmp_path / "one")
    assert np.isnan(pd.read_csv(tmp_path / "one/datasets.csv").auroc_sd.iloc[0])
    with pytest.raises(ValueError, match="both classes"):
        simulate({**config, "intercept": 1000}, tmp_path / "failed")
    assert not (tmp_path / "failed").exists()


def test_interrupt_resume_and_unexpected_files(tmp_path, config, monkeypatch):
    output = tmp_path / "resume"
    calls = []

    def interrupt(config, i, r, params):
        calls.append((i, r))
        if len(calls) == 3:
            raise KeyboardInterrupt
        return trial(config, i, r, params)

    monkeypatch.setattr(simulation, "trial", interrupt)
    with pytest.raises(KeyboardInterrupt):
        simulate(config, output)
    assert not output.exists()
    (folder,) = (tmp_path / ".statxai-checkpoints" / output.name).iterdir()
    assert sorted(p.name for p in folder.iterdir()) == ["0-0.json", "0-1.json"]
    extra = folder / "unrelated.bin"
    extra.write_text("not a checkpoint")
    with pytest.raises(ValueError, match="Unexpected checkpoint"):
        simulate(config, output)
    extra.unlink()
    (folder / "incomplete.tmp").write_text("{")
    resumed = simulate(config, output)
    assert resumed["cached"] == 2
    assert calls[3:] == [(0, 2), (1, 0), (1, 1), (1, 2)]
    simulate(config, tmp_path / "uninterrupted")
    compare_science(output, tmp_path / "uninterrupted")


def test_failed_worker_and_symlinked_cache(tmp_path, config):
    # With this seed, the first two-row training dataset has only one class.
    config.update(sizes=[2], workers=2, refits=1, interactions=[False], repetitions=1)
    output = tmp_path / "failed"
    with pytest.raises(
        ValueError, match="Dataset 0-0 failed: Replicate 0 contains only one class"
    ):
        simulate(config, output)
    assert not output.exists()
    (tmp_path / ".statxai-checkpoints" / "alias").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="Symlinked checkpoint"):
        simulate(config, tmp_path / "alias")
