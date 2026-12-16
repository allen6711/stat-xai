"""Run individual studies or a small end-to-end check in new directories."""

import argparse
import json
from pathlib import Path

from .regression import check_revision, compare_reports, read, sha
from .report_data import METHODS, MODELS, require
from .runtime import CONFIGS, environment, experiment, fresh_directory, render


def check_fits(run, refits, features, methods):
    records = run["records"]
    require(run["completed"] == refits and len(records) == refits + 1, "Incomplete fits")
    require(len(run["names"]) == features and run["n_test"] == 143, "Incorrect WDBC shape")
    for i, record in enumerate(records):
        require(record["replicate"] == i, "Incorrect replicate")
        require(set(record["methods"]) == set(methods), "Incorrect attribution methods")
        for result in record["methods"].values():
            require(len(result["values"]) == features, "Incorrect attribution length")


def smoke(output, env):
    for name in CONFIGS:
        experiment(name, output / name, env, smoke=True)
        check_revision(read(output / name / "run.json"), name)

    check_fits(read(output / "pilot/run.json"), 5, 30, ["shapley"])
    models = read(output / "methods/run.json")["models"]
    require(models.keys() == MODELS.keys(), "Missing model")
    for run in models.values():
        check_fits(run, 3, 30, METHODS)
    biomedical = read(output / "biomedical/run.json")
    require(
        biomedical["completed"] == 9 and biomedical["refits"] == 18, "Incomplete biomedical"
    )
    for filename in biomedical["files"]:
        run = read(output / "biomedical" / filename)
        check_fits(run, 2, 31 if run["condition"] == "injected" else 30, METHODS)

    simulation = read(output / "simulation/run.json")
    require(
        simulation["settings"] == 8
        and simulation["completed"] == 16
        and simulation["model_fits"] == 176
        and simulation["cached"] == 0,
        "Incomplete simulation smoke run",
    )
    for filename in ("datasets.csv", "settings.csv"):
        require(
            sha(output / "simulation" / filename) == simulation["files"][filename],
            f"Invalid {filename}",
        )
    analytical = read(output / "analytical/run.json")
    require(analytical["completed"] == len(analytical["diagnostics"]) == 7, "Analytical grid")
    reports = output / "reports"
    render("results", reports, env)
    errors = []
    summary = compare_reports(reports, Path("results"), errors, new_timings=False)
    require(not errors, f"Rendered table differences {errors[:2]}")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=[*CONFIGS, "figures", "smoke"])
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    output = args.root / args.study
    fresh_directory(output)
    env = environment(trees=args.study in ("methods", "biomedical", "smoke"))
    if args.study == "smoke":
        smoke(output, env)
    elif args.study == "figures":
        render("results", output, env)
    else:
        experiment(args.study, output, env)


if __name__ == "__main__":
    main()
