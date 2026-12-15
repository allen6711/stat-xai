"""Validate experimental designs before any model fits."""

import math

BIOMEDICAL_KEYS = {
    "subsample_size",
    "subsample_seed",
    "proxy_source",
    "proxy_seed",
    "proxy_rho",
    "check_seeds",
}


def _require_keys(settings, keys, name):
    if not isinstance(settings, dict):
        raise ValueError(f"{name} must be a mapping")
    if missing := keys - settings.keys():
        raise ValueError(f"Missing {name} settings: {', '.join(sorted(missing))}")
    if extra := settings.keys() - keys:
        raise ValueError(f"Unknown {name} settings: {', '.join(sorted(map(str, extra)))}")


def positive_count(value, name):
    # YAML booleans are also instances of int in Python.
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def validate_seed(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def validate_bootstrap(refits, seed):
    validate_seed(seed, "bootstrap_seed")
    positive_count(refits, "refits")


def validate_donors(count, n_train=None):
    positive_count(count, "donors")
    # TreeExplainer can otherwise silently subsample a larger background.
    if count > 100 or (n_train is not None and count > n_train):
        raise ValueError("donors cannot exceed 100 or the number of training cases")


def _positive_number(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


def _validate_model(name, parameters):
    if name == "logistic":
        _require_keys(parameters, {"penalty", "solver", "C", "max_iter"}, name)
        if parameters["penalty"] != "l2" or parameters["solver"] != "lbfgs":
            raise ValueError("Logistic regression requires penalty=l2 and solver=lbfgs")
        _positive_number(parameters["C"], "C")
        positive_count(parameters["max_iter"], "max_iter")
        return

    common = {"n_estimators", "max_depth"}
    if name == "forest":
        _require_keys(parameters, common | {"min_samples_leaf", "max_features"}, name)
        positive_count(parameters["min_samples_leaf"], "min_samples_leaf")
        if parameters["max_features"] != "sqrt":
            raise ValueError("Expected max_features=sqrt")
    elif name == "xgboost":
        _require_keys(
            parameters,
            common | {"learning_rate", "subsample", "colsample_bytree", "tree_method"},
            name,
        )
        if parameters["tree_method"] != "hist":
            raise ValueError("Expected tree_method=hist")
        _positive_number(parameters["learning_rate"], "learning_rate")
        for key in ("subsample", "colsample_bytree"):
            _positive_number(parameters[key], key)
            if parameters[key] > 1:
                raise ValueError(f"{key} cannot exceed 1")
    else:
        raise ValueError(f"Unsupported model {name}")
    for key in common:
        positive_count(parameters[key], key)


def _validate_biomedical(config):
    if set(config["models"]) != {"logistic", "forest", "xgboost"} or set(config["methods"]) != {
        "shapley",
        "permutation",
        "sage",
    }:
        raise ValueError("Biomedical runs require all three models and attribution methods")
    positive_count(config["subsample_size"], "subsample_size")
    if config["subsample_size"] < 2:
        raise ValueError("subsample_size must accommodate both classes")
    validate_donors(config["donors"], config["subsample_size"])
    validate_seed(config["proxy_seed"], "proxy_seed")
    if not isinstance(config["proxy_source"], str) or not config["proxy_source"].strip():
        raise ValueError("proxy_source must name a feature")
    rho = config["proxy_rho"]
    if type(rho) not in (int, float) or not -1 <= rho <= 1:
        raise ValueError("proxy_rho must be finite and in [-1, 1]")
    seeds = config["check_seeds"]
    if not isinstance(seeds, list) or not seeds:
        raise ValueError("check_seeds must be a nonempty list")
    for seed in seeds:
        validate_seed(seed, "check_seeds")
    if len(set(seeds)) != len(seeds) or config["attribution_seed"] in seeds:
        raise ValueError("check_seeds must be distinct and exclude attribution_seed")


def _validate_ranking(config, n_features):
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
    if config["background"] != "original":
        raise ValueError("Expected the fixed original training background")


def _finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def validate_rho(rho):
    if type(rho) not in (float, int) or not -1 <= rho <= 1:
        raise ValueError("rho must be a finite number in [-1, 1]")


def validate_analytical(config):
    _require_keys(config, {"rho", "seed", "draws"}, "analytical")
    validate_seed(config["seed"], "seed")
    if type(config["draws"]) is not int or config["draws"] < 2:
        raise ValueError("draws must be an integer of at least two")
    correlations = config["rho"]
    if not isinstance(correlations, list) or not correlations:
        raise ValueError("rho must be a nonempty list")
    for rho in correlations:
        validate_rho(rho)
    if len(set(correlations)) != len(correlations):
        raise ValueError("rho settings must be distinct")


def validate_simulation(config):
    required = {
        "seed",
        "sizes",
        "correlations",
        "interactions",
        "repetitions",
        "test_size",
        "workers",
        "effects",
        "intercept",
        "interaction",
        "noise",
        "refits",
        "model_seed",
        "models",
        "methods",
        "background",
        "k",
    }
    _require_keys(config, required, "simulation")
    for key in ("seed", "model_seed"):
        validate_seed(config[key], key)
    if config["model_seed"] >= 2**32:
        raise ValueError("model_seed must fit in an unsigned 32-bit integer")
    for key in ("workers", "repetitions", "noise", "refits", "test_size"):
        positive_count(config[key], key)
    if config["test_size"] < 2:
        raise ValueError("test_size must accommodate two classes")
    for key, valid in (
        ("sizes", lambda n: type(n) is int and n >= 2),
        ("correlations", lambda r: _finite(r) and -1 <= r <= 1),
        ("interactions", lambda active: type(active) is bool),
    ):
        axis = config[key]
        if (
            not isinstance(axis, list)
            or not axis
            or not all(map(valid, axis))
            or len(set(axis)) != len(axis)
        ):
            raise ValueError(f"{key} must be a nonempty list of distinct valid values")
    effects = config["effects"]
    if not isinstance(effects, list) or len(effects) != 3 or not all(map(_finite, effects)):
        raise ValueError("effects must have three finite coefficients")
    for key in ("intercept", "interaction"):
        if not _finite(config[key]):
            raise ValueError(f"{key} must be finite")
    _require_keys(config["models"], {"logistic"}, "simulation models")
    _validate_model("logistic", config["models"]["logistic"])
    if config["methods"] != ["shapley"]:
        raise ValueError("Simulation requires Shapley attribution only")
    _validate_ranking(config, len(effects) + 1 + config["noise"])


def validate_config(config, n_features=30, n_train=None, *, biomedical=False):
    if not isinstance(config, dict):
        raise ValueError("Expected a configuration mapping")
    if not biomedical and ("rho" in config or "draws" in config):
        validate_analytical(config)
        return
    required = {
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
    optional = {"donors", "donor_seed", "attribution_seed", "permutations", "orders"}
    if not biomedical and "sizes" in config:
        validate_simulation(config)
        return
    models = config.get("models")
    methods = config.get("methods")
    if not isinstance(models, dict) or not models:
        raise ValueError("models must contain at least one model")
    for name, parameters in models.items():
        _validate_model(name, parameters)
    if (
        not isinstance(methods, list)
        or not methods
        or any(m not in ("shapley", "permutation", "sage") for m in methods)
        or len(set(methods)) != len(methods)
    ):
        raise ValueError("Expected distinct methods from shapley, permutation and sage")
    if "sage" in methods or ("shapley" in methods and models.keys() - {"logistic"}):
        required.update(("donors", "donor_seed"))
    if "permutation" in methods:
        required.update(("attribution_seed", "permutations"))
    if "sage" in methods:
        required.update(("attribution_seed", "orders"))
    biomedical = biomedical or bool(BIOMEDICAL_KEYS & config.keys())
    if biomedical:
        required.update(BIOMEDICAL_KEYS)
    _require_keys(config, required | (config.keys() & optional), "experiment")

    validate_bootstrap(config["refits"], config["bootstrap_seed"])
    for key in ("split_seed", "model_seed", "subsample_seed"):
        if key not in config:
            continue
        if type(config[key]) is not int or not 0 <= config[key] < 2**32:
            raise ValueError(f"{key} must be an integer between 0 and 2**32 - 1")
    fraction = config["test_fraction"]
    if not isinstance(fraction, float) or not 0 < fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1, exclusive")
    _validate_ranking(config, n_features)
    for key in ("donor_seed", "attribution_seed"):
        if key in config:
            validate_seed(config[key], key)
    for key in ("permutations", "orders"):
        if key in config:
            positive_count(config[key], key)
    if "donors" in config:
        validate_donors(config["donors"], n_train)
    if biomedical:
        _validate_biomedical(config)
