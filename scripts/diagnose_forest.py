"""Inspect tree splits for forest fits flagged by a strict comparison."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from threadpoolctl import threadpool_limits

from statxai.biomedical import scenarios
from statxai.datasets import wdbc
from statxai.io import load_config
from statxai.metrics import prediction_metrics
from statxai.models import fit_model, positive_probability
from statxai.regression import read


def affected(differences):
    for row in differences:
        file = re.fullmatch(
            r"biomedical/(original|subsample|injected)_forest.json", row["experiment"]
        )
        fit = re.fullmatch(r"records\[replicate=(\d+)\]", row["record"])
        if (
            file
            and fit
            and (
                row["field"] in ("auroc", "log_loss")
                or row["field"].startswith("methods.shapley.values[")
            )
        ):
            yield file[1], int(fit[1])


def inspect_fits(comparison):
    config = load_config("configs/biomedical.yaml")
    data = wdbc(config["split_seed"], config["test_fraction"])
    samples = scenarios(data, config)
    evidence = {}
    for condition, replicate in sorted(set(affected(comparison["differences"]))):
        sample = samples[condition]
        archive = read(Path(f"results/biomedical/{condition}_forest.json"))
        ids = archive["records"][replicate]["train_indices"]
        positions = {index: i for i, index in enumerate(sample.train_indices)}
        rows = [positions[index] for index in ids]
        # sklearn uses float32 predictors for splitting. Hash what the trees see.
        x, y = sample.x_train[rows], sample.y_train[rows]
        model = fit_model("forest", x, y, config["models"]["forest"], config["model_seed"])
        probabilities = positive_probability(model, sample.x_eval)
        trees = []
        for estimator in model.estimators_:
            tree = estimator.tree_
            trees.append(
                {
                    "seed": estimator.random_state,
                    "features": tree.feature.tolist(),
                    "thresholds": tree.threshold.tolist(),
                    "weighted_counts": tree.weighted_n_node_samples.tolist(),
                }
            )
        evidence[f"{condition}/{replicate}"] = {
            "inputs": hashlib.sha256(
                x.astype("<f4").tobytes() + y.astype("u1").tobytes()
            ).hexdigest(),
            "prediction": prediction_metrics(sample.y_eval, probabilities),
            "trees": trees,
        }
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path)
    with threadpool_limits(limits=1):
        print(json.dumps(inspect_fits(read(parser.parse_args().comparison)), allow_nan=False))
