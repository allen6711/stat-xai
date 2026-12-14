import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from statxai.bootstrap import bootstrap_indices, evaluate
from statxai.cli import main
from statxai.datasets import wdbc
from statxai.io import load_config, save_json
from statxai.models import fit_logistic

ROOT = Path(__file__).parents[1]
PILOT = ROOT / "configs/pilot.yaml"


@pytest.mark.parametrize(
    "field,value",
    [
        ("bootstrap_seed", None),
        ("bootstrap_seed", -1),
        ("bootstrap_seed", True),
        ("split_seed", 2**32),
        ("model_seed", 1.5),
        ("test_fraction", 1.0),
        ("refits", 0),
        ("refits", 1.5),
        ("refits", True),
        ("k", []),
        ("k", [0]),
        ("k", [31]),
        ("k", [3, 3]),
        ("k", [True]),
        ("k", "5"),
        ("models.logistic.C", 0),
        ("models.logistic.C", float("nan")),
        ("models.logistic.C", float("inf")),
        ("models.logistic.C", True),
        ("models.logistic.max_iter", -1),
        ("models.logistic.max_iter", 1.5),
        ("models.logistic.penalty", "l1"),
        ("models.logistic.solver", None),
    ],
)
def test_invalid_settings_are_rejected_when_loading(tmp_path, field, value):
    config = load_config(PILOT)
    settings = config
    *parents, key = field.split(".")
    for parent in parents:
        settings = settings[parent]
    settings[key] = value
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match=key):
        load_config(path)


def test_incomplete_or_unknown_settings_are_rejected_before_fitting():
    config = load_config(PILOT)
    data = wdbc(config["split_seed"], config["test_fraction"])
    with pytest.raises(ValueError, match="refit_seed"):
        evaluate(data, {**config, "refit_seed": 123})
    del config["models"]["logistic"]["C"]
    with pytest.raises(ValueError, match="Missing logistic settings: C"):
        evaluate(data, config)


def test_bootstrap_requires_a_seed():
    with pytest.raises(ValueError, match="bootstrap_seed"):
        next(bootstrap_indices(426, 1, None))


def test_invalid_cli_override_does_not_write(tmp_path, capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["pilot", str(PILOT), str(tmp_path), "--refits", "0"])
    assert exit_info.value.code == 2
    assert "refits must be a positive integer" in capsys.readouterr().err
    assert not (tmp_path / "run.json").exists()


def test_nonconvergence_aborts_without_saving(tmp_path, capsys):
    config = load_config(PILOT)
    config["models"]["logistic"]["max_iter"] = 1
    path = tmp_path / "low-limit.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(SystemExit) as exit_info:
        main(["pilot", str(path), str(tmp_path)])
    assert exit_info.value.code == 2
    assert "failed to converge in replicate 0" in capsys.readouterr().err
    assert not (tmp_path / "run.json").exists()


def test_nonconvergence_after_reference_identifies_refit(monkeypatch, tmp_path, capsys):
    limits = iter([2000, 1])

    def fit_with_limit(x, y, parameters, seed):
        return fit_logistic(x, y, {**parameters, "max_iter": next(limits)}, seed)

    monkeypatch.setattr("statxai.bootstrap.fit_logistic", fit_with_limit)
    with pytest.raises(SystemExit) as failed:
        main(["pilot", str(PILOT), str(tmp_path), "--refits", "1"])
    assert failed.value.code == 2
    assert "failed to converge in replicate 1" in capsys.readouterr().err
    assert not (tmp_path / "run.json").exists()


def test_cli_requires_output_and_protects_existing_results(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    archive = Path("results/pilot/run.json")
    save_json(archive, {"completed": 100})
    original = archive.read_bytes()
    with pytest.raises(SystemExit) as missing:
        main(["pilot", str(PILOT), "--refits", "5"])
    assert missing.value.code == 2
    assert "output" in capsys.readouterr().err

    changed = load_config(PILOT)
    changed["bootstrap_seed"] += 1
    Path("changed.yaml").write_text(yaml.safe_dump(changed))
    for args in (
        ["changed.yaml", "results/pilot"],
        [str(PILOT), "results/pilot", "--refits", "5"],
    ):
        with pytest.raises(SystemExit) as conflict:
            main(["pilot", *args])
        assert conflict.value.code == 2
        assert "already exists" in capsys.readouterr().err
        assert archive.read_bytes() == original


def test_writer_never_replaces_results_or_leaves_partial_files(tmp_path):
    path = tmp_path / "run.json"
    with pytest.raises(ValueError):
        save_json(path, {"invalid": float("nan")})
    assert not list(tmp_path.iterdir())
    save_json(path, {"completed": 100})
    with pytest.raises(FileExistsError):
        save_json(path, {"completed": 5})
    assert json.loads(path.read_text()) == {"completed": 100}
    assert list(tmp_path.iterdir()) == [path]


def test_explicit_scratch_run_reproduces_archived_prefix(tmp_path):
    main(["pilot", str(PILOT), str(tmp_path), "--refits", "5"])
    run = json.loads((tmp_path / "run.json").read_text())
    archive = json.loads((ROOT / "results/pilot/run.json").read_text())
    assert run["completed"] == run["config"]["refits"] == 5
    for row, archived in zip(run["records"], archive["records"][:6], strict=True):
        assert row["train_indices"] == archived["train_indices"]
        np.testing.assert_allclose(
            row["methods"]["shapley"]["values"],
            archived["methods"]["shapley"]["values"],
            atol=1e-10,
        )
