"""Run WDBC attribution studies, the Gaussian simulation or the analytical benchmark."""

import argparse
import os
from pathlib import Path
from time import perf_counter

from .analytical import benchmark
from .biomedical import biomedical
from .bootstrap import evaluate
from .datasets import wdbc
from .io import execution_metadata, load_config, save_json, source_revision


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "experiment", choices=["pilot", "methods", "biomedical", "simulation", "analytical"]
    )
    parser.add_argument("config", type=Path, help="Path to the YAML configuration")
    parser.add_argument("output", type=Path, help="Directory without an existing run.json")
    parser.add_argument("--refits", type=int, help="Override the number of bootstrap samples")
    args = parser.parse_args(argv)

    path = args.output / "run.json"
    if args.output.is_symlink() or (args.output.exists() and not args.output.is_dir()):
        parser.error(f"Expected a non-symlink output directory at {args.output}")
    if os.path.lexists(path):
        parser.error(f"{path} already exists. Choose a different output directory.")
    try:
        config = load_config(args.config)
        if args.experiment == "analytical":
            if args.refits is not None:
                raise ValueError("--refits does not apply to the analytical benchmark")
            if "rho" not in config:
                raise ValueError("Expected an analytical configuration")
            start = perf_counter()
            metadata = {"config": config, **execution_metadata(config), **source_revision()}
            result = benchmark(config)
            save_json(path, {**metadata, **result, "seconds": perf_counter() - start})
            print(f"Saved {result['completed']} analytical settings to {path}")
            return
        if "rho" in config:
            raise ValueError("Use the analytical command for the Gaussian benchmark")
        if args.refits is not None:
            config["refits"] = args.refits
        if args.experiment == "simulation":
            from .simulation import simulate

            manifest = simulate(config, args.output)
            print(
                f"Saved {manifest['completed']} datasets ({manifest['cached']} cached) "
                f"and {manifest['refits']} refits to {path}"
            )
            return
        if "sizes" in config:
            raise ValueError("Use the simulation command for synthetic configurations")
        if args.experiment == "biomedical":
            manifest = biomedical(config, args.output)
            print(
                f"Saved {manifest['refits']} refits across {manifest['completed']} runs to {path}"
            )
            return
        if "subsample_size" in config:
            raise ValueError("Use the biomedical command for the sensitivity experiment")
        metadata = {**execution_metadata(config), **source_revision()}
        data = wdbc(config["split_seed"], config["test_fraction"])
        pilot = args.experiment == "pilot"
        if pilot and (
            set(config["models"]) != {"logistic"} or config["methods"] != ["shapley"]
        ):
            raise ValueError("Use the methods command for additional models or methods")
        runs = {name: evaluate(data, config, name) for name in config["models"]}
        result = runs["logistic"] if pilot else {"models": runs}
        save_json(path, {**metadata, **result})
    except (ValueError, RuntimeError, OSError, ArithmeticError) as error:
        parser.error(str(error))

    print(f"Saved {config['refits']} refits per model to {path}")
    for run in runs.values():
        print(
            f"{run['model']} reference AUROC {run['records'][0]['auroc']:.6f}, "
            f"mean refit AUROC {run['summary']['auroc']['mean']:.6f}"
        )


if __name__ == "__main__":
    main()
