"""Run the logistic regression pilot from the project root."""

import argparse
import os
from pathlib import Path

from .bootstrap import evaluate
from .datasets import wdbc
from .io import execution_metadata, load_config, save_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=["pilot"])
    parser.add_argument("config", type=Path, help="Path to the pilot YAML configuration")
    parser.add_argument("output", type=Path, help="Directory without an existing run.json")
    parser.add_argument("--refits", type=int, help="Override the number of bootstrap samples")
    args = parser.parse_args(argv)

    path = args.output / "run.json"
    if os.path.lexists(path):
        parser.error(f"{path} already exists. Choose a different output directory.")
    try:
        config = load_config(args.config)
        if args.refits is not None:
            config["refits"] = args.refits
        metadata = execution_metadata()
        data = wdbc(config["split_seed"], config["test_fraction"])
        result = evaluate(data, config)
        save_json(path, {**metadata, **result})
    except (ValueError, RuntimeError, OSError) as error:
        parser.error(str(error))

    print(f"Saved {result['completed']} refits to {path}")
    print(f"Reference AUROC {result['records'][0]['auroc']:.6f}")
    print(f"Mean refit AUROC {result['summary']['auroc']['mean']:.6f}")


if __name__ == "__main__":
    main()
