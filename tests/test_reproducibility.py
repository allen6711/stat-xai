"""Exercise the safeguards used by Make and full-history CI checkouts."""

import json
import shutil
from pathlib import Path
from subprocess import CompletedProcess

import pytest

from statxai import integrity, runtime
from statxai.regression import historical_sources, read, verify_manifest
from statxai.visualization import verify_figure


def test_loader_keeps_user_path_and_requires_a_working_probe(tmp_path, monkeypatch):
    key = "DYLD_FALLBACK_LIBRARY_PATH"
    monkeypatch.setenv(key, "provided")
    monkeypatch.setattr(runtime.sys, "platform", "darwin")
    monkeypatch.setattr(runtime, "_library_dirs", lambda: [tmp_path])
    monkeypatch.setattr(runtime, "_probe", lambda env: CompletedProcess([], 0))
    assert runtime.environment()[key] == "provided"

    def probe(env):
        valid = env[key] == f"{tmp_path}:provided"
        return CompletedProcess([], 0 if valid else 1, stderr="missing runtime")

    monkeypatch.setattr(runtime, "_probe", probe)
    with pytest.raises(RuntimeError, match="libomp"):
        runtime.environment()
    (tmp_path / "libomp.dylib").touch()
    assert runtime.environment()[key] == f"{tmp_path}:provided"


def test_output_cannot_alias_archives_or_reuse_an_existing_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    results = tmp_path / "results"
    results.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(results, target_is_directory=True)
    with pytest.raises(ValueError, match="scratch"):
        runtime.fresh_directory(alias / "new")
    assert not list(results.iterdir())
    study = tmp_path / "second"
    runtime.fresh_directory(study)
    with pytest.raises(FileExistsError):
        runtime.fresh_directory(study)


def test_history_requires_git_object_and_matching_digest(tmp_path, monkeypatch):
    path = tmp_path / "run.json"
    archive = read(Path("results/analytical/run.json"))
    monkeypatch.setattr(integrity, "SOURCE_COUNTS", {str(path): 13})
    path.write_text(json.dumps(dict(archive, git_commit="0" * 40)))
    with pytest.raises(ValueError, match="full Git checkout"):
        integrity.verify_history()
    archive["source_sha256"]["analytical.py"] = "0" * 64
    path.write_text(json.dumps(archive))
    with pytest.raises(ValueError, match="Source mismatch"):
        historical_sources(path)


def test_missing_and_changed_report_outputs(tmp_path, monkeypatch):
    inputs = Path("results").resolve()
    shutil.copytree("reports", tmp_path / "reports")
    monkeypatch.chdir(tmp_path)
    csv = Path("reports/tables/pilot.csv")
    csv.write_text("changed")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        verify_manifest(Path("reports"), inputs)
    csv.unlink()
    with pytest.raises(FileNotFoundError):
        verify_manifest(Path("reports"), inputs)


def test_broken_svg_reference(tmp_path):
    stem = tmp_path / "sample"
    shutil.copyfile("reports/figures/runtime.png", stem.with_suffix(".png"))
    stem.with_suffix(".svg").write_text('<svg><path id="a"/><use href="#b"/></svg>')
    with pytest.raises(ValueError, match="Missing reference"):
        verify_figure(stem)
