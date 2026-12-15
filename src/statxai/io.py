"""Experiment configurations and reproducible run records."""

import hashlib
import json
import platform
import subprocess
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml

from .validation import validate_config


class _ConfigLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep)
        if len(mapping) != len(node.value):
            raise ValueError(f"Duplicate YAML setting in mapping at {node.start_mark}")
        return mapping


def load_config(path):
    try:
        config = yaml.load(Path(path).read_text(encoding="utf-8"), Loader=_ConfigLoader)
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid YAML in {path}: {error}") from error
    validate_config(config)
    return config


def execution_metadata(config):
    if "rho" in config:
        packages = ["statxai", "numpy", "pyyaml"]
        sampling = {"rng": "numpy.random.SeedSequence.spawn and default_rng.standard_normal"}
    else:
        packages = ["statxai", "numpy", "scipy", "scikit-learn", "pyyaml", "threadpoolctl"]
        if "sizes" in config:
            packages.append("pandas")
        if "xgboost" in config["models"]:
            packages.append("xgboost")
        if "shapley" in config["methods"] and config["models"].keys() - {"logistic"}:
            packages.append("shap")
        sampling = {"bootstrap_rng": "numpy.random.default_rng().integers", "thread_limit": 1}
    sources = sorted(Path(__file__).parent.glob("*.py"))
    return {
        "started_at_utc": datetime.now(UTC).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {name: version(name) for name in packages},
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        **sampling,
    }


def source_revision():
    def git(*args):
        return subprocess.check_output(
            ["git", *args], cwd=Path(__file__).parent, text=True, stderr=subprocess.DEVNULL
        ).strip()

    try:
        return {
            "git_commit": git("rev-parse", "HEAD"),
            "git_dirty": bool(git("status", "--porcelain")),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": None, "git_dirty": None}


def save_json(path, result):
    """Publish a complete result without ever replacing an existing file."""
    path = Path(path)
    if path.parent.is_symlink():
        raise ValueError(f"Refusing symlinked output directory {path.parent}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp") as tmp:
        json.dump(result, tmp, indent=2, allow_nan=False)
        tmp.write("\n")
        tmp.flush()
        # Creating a link fails atomically if a concurrent run already saved this path.
        path.hardlink_to(tmp.name)
