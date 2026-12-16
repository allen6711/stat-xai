"""Verify published research inputs and reports in a full Git checkout."""

import json
from pathlib import Path

import pandas as pd

from .regression import historical_sources, read, verify_manifest
from .report_data import build_tables, load_archives, require
from .visualization import DPI, verify_figure

FIGURES = (
    "analytical discrimination frequency importance proxy rank_matrix runtime sample_size"
).split()
SOURCE_COUNTS = {
    "results/biomedical/run.json": 10,
    "results/simulation/run.json": 12,
    "results/analytical/run.json": 13,
    "reports/manifest.json": 6,
}


def verify_history():
    evidence = {}
    for name, count in SOURCE_COUNTS.items():
        result = historical_sources(Path(name))
        require(
            isinstance(result, dict) and result["verified"] == count,
            f"Incomplete source evidence for {name} ({result}). Use a full Git checkout.",
        )
        evidence[name] = result
    return evidence


def verify():
    reports = Path("reports")
    results = Path("results")
    pilot, runs, settings, _, hashes = load_archives(results)
    manifest = verify_manifest(reports, results)
    require(manifest["input_sha256"] == hashes, "Report input inventory mismatch")
    require(manifest["png_dpi"] == DPI and manifest["backend"].lower() == "agg", "Renderer")
    sources = read(results / "biomedical/run.json")["source_sha256"]
    require(all(run["source_sha256"] == sources for run in runs), "Biomedical source mismatch")

    tables = build_tables(pilot, runs, settings)
    files = {f"figures/{name}.{ext}" for name in FIGURES for ext in ("png", "svg")}
    files.update(f"tables/{name}.csv" for name in tables)
    require(files == manifest["output_sha256"].keys(), "Report output inventory mismatch")
    for name, expected in tables.items():
        saved = pd.read_csv(
            reports / "tables" / f"{name}.csv",
            float_precision="round_trip",
            index_col=0 if name == "rank_correlations" else None,
        )
        require(saved.equals(expected), f"Incorrect table schema or data in {name}.csv")
    for name in FIGURES:
        verify_figure(reports / "figures" / name)

    require(len(pilot["source_sha256"]) == 8, "Incomplete pilot source hashes")
    return {
        "archives": len(hashes),
        "outputs": len(files),
        "tables": {name: frame.shape for name, frame in tables.items()},
        "figure_pairs": len(FIGURES),
        "history": verify_history(),
        "pilot": "Eight source hashes, no recorded revision. Historical source unverified.",
    }


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
