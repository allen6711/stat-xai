"""Independent Gaussian signals, a correlated proxy and null covariates."""

from itertools import product

import numpy as np
from scipy.special import expit

from .datasets import DataSplit
from .validation import validate_simulation


def design(config):
    validate_simulation(config)
    return list(product(config["sizes"], config["correlations"], config["interactions"]))


def dataset_seeds(seed, setting, repeat):
    dgp, bootstrap = np.random.SeedSequence([seed, setting, repeat]).spawn(2)
    return dgp, int(bootstrap.generate_state(1, dtype=np.uint64)[0])


def generate(n, rho, active, config, rng):
    names = ["signal_1", "signal_2", "signal_3", "proxy"]
    names.extend(f"noise_{j + 1}" for j in range(config["noise"]))
    # Draw once in row order. The original fourth column supplies the proxy innovation.
    x = rng.normal(size=(n + config["test_size"], len(names)))
    x[:, 3] = rho * x[:, 0] + np.sqrt(1 - rho**2) * x[:, 3]
    eta = config["intercept"] + x[:, :3] @ config["effects"]
    if active:
        eta += config["interaction"] * x[:, 0] * x[:, 1]
    y = rng.binomial(1, expit(eta))
    return DataSplit(
        x_train=x[:n],
        y_train=y[:n],
        x_eval=x[n:],
        y_eval=y[n:],
        feature_names=names,
        train_indices=np.arange(n),
        eval_indices=np.arange(n, len(y)),
        dataset="Gaussian simulation",
        classes=("negative", "positive"),
    )
