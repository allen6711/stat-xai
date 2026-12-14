"""Pilot configuration and reproducible run records."""

import hashlib
import json
import math
import platform
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml


def _require_keys(settings, keys, name):
    if not isinstance(settings, dict):
        raise ValueError(f"{name} must be a mapping")
    if missing := keys - settings.keys():
        raise ValueError(f"Missing {name} settings: {', '.join(sorted(missing))}")
    if extra := settings.keys() - keys:
        raise ValueError(f"Unknown {name} settings: {', '.join(sorted(map(str, extra)))}")


def validate_bootstrap(refits, seed):
    # YAML booleans are also instances of int in Python.
    if type(seed) is not int or seed < 0:
        raise ValueError("bootstrap_seed must be a nonnegative integer")
    if type(refits) is not int or refits < 1:
        raise ValueError("refits must be a positive integer")


def validate_config(config, n_features=30):
    """Check the Wisconsin logistic pilot settings before fitting any model."""
    keys = {
        "split_seed",
        "test_fraction",
        "bootstrap_seed",
        "refits",
        "model_seed",
        "models",
        "background",
        "methods",
        "k",
    }
    _require_keys(config, keys, "pilot")
    validate_bootstrap(config["refits"], config["bootstrap_seed"])
    for key in ("split_seed", "model_seed"):
        if type(config[key]) is not int or not 0 <= config[key] < 2**32:
            raise ValueError(f"{key} must be an integer between 0 and 2**32 - 1")
    fraction = config["test_fraction"]
    if not isinstance(fraction, float) or not 0 < fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1, exclusive")

    ks = config["k"]
    if (
        not isinstance(ks, list)
        or not ks
        or any(type(k) is not int or not 1 <= k <= n_features for k in ks)
        or len(set(ks)) != len(ks)
    ):
        raise ValueError(
            f"k must be a nonempty list of distinct integers from 1 to {n_features}"
        )
    if config["background"] != "original" or config["methods"] != ["shapley"]:
        raise ValueError("The pilot requires Shapley values with the original background")

    _require_keys(config["models"], {"logistic"}, "models")
    logistic = config["models"]["logistic"]
    _require_keys(logistic, {"penalty", "solver", "C", "max_iter"}, "logistic")
    if logistic["penalty"] != "l2" or logistic["solver"] != "lbfgs":
        raise ValueError("The pilot requires penalty=l2 and solver=lbfgs")
    strength = logistic["C"]
    if type(strength) not in (int, float) or not math.isfinite(strength) or strength <= 0:
        raise ValueError("C must be finite and positive")
    if type(logistic["max_iter"]) is not int or logistic["max_iter"] < 1:
        raise ValueError("max_iter must be a positive integer")


def load_config(path):
    try:
        config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid YAML in {path}: {error}") from error
    validate_config(config)
    return config


def execution_metadata():
    packages = ["statxai", "numpy", "scipy", "scikit-learn", "pyyaml", "threadpoolctl"]
    sources = sorted(Path(__file__).parent.glob("*.py"))
    return {
        "started_at_utc": datetime.now(UTC).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {name: version(name) for name in packages},
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        "bootstrap_rng": "numpy.random.default_rng().integers",
        "thread_limit": 1,
    }


def save_json(path, result):
    """Publish a complete result without ever replacing an existing file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp") as tmp:
        json.dump(result, tmp, indent=2, allow_nan=False)
        tmp.write("\n")
        tmp.flush()
        # Creating a link fails atomically if a concurrent run already saved this path.
        path.hardlink_to(tmp.name)
