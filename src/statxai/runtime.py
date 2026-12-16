"""Run the scientific CLIs with isolated destinations and a tested loader environment."""

import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

CONFIGS = {
    "pilot": "pilot",
    "methods": "attribution",
    "biomedical": "biomedical",
    "simulation": "simulation_full",
    "analytical": "analytical",
}


def fresh_directory(path):
    if any(path.resolve().is_relative_to(Path(p).resolve()) for p in ("results", "reports")):
        raise ValueError("Use a fresh scratch directory outside results and reports")
    path.mkdir(parents=True, exist_ok=False)


def _library_dirs():
    yield Path(sysconfig.get_path("platlib")) / "sklearn/.dylibs"
    if prefix := os.environ.get("CONDA_PREFIX"):
        yield Path(prefix) / "lib"
    if brew := shutil.which("brew"):
        prefix = subprocess.run([brew, "--prefix", "libomp"], capture_output=True, text=True)
        if prefix.returncode == 0:
            yield Path(prefix.stdout.strip()) / "lib"


def _probe(env):
    return subprocess.run(
        [sys.executable, "-c", "import xgboost"], env=env, capture_output=True, text=True
    )


def environment(*, trees=True):
    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".cache/matplotlib"))
    env.setdefault("XDG_CACHE_HOME", str(Path.cwd() / ".cache"))
    env["MPLBACKEND"] = "Agg"
    if not trees:
        return env
    # dyld reads its search path when the child interpreter starts.
    probe = _probe(env)
    if probe.returncode == 0:
        return env
    if sys.platform == "darwin":
        key = "DYLD_FALLBACK_LIBRARY_PATH"
        for directory in _library_dirs():
            if not (directory / "libomp.dylib").is_file():
                continue
            candidate = env.copy()
            candidate[key] = os.pathsep.join(filter(None, [str(directory), env.get(key)]))
            if _probe(candidate).returncode == 0:
                print(f"Using OpenMP fallback in {directory}", flush=True)
                return candidate
        hint = "Check libomp.dylib, Homebrew libomp or DYLD_FALLBACK_LIBRARY_PATH."
    else:
        hint = "Check the OpenMP runtime (libgomp1 on Ubuntu)."
    raise RuntimeError(f"XGBoost import failed. {hint}\n{probe.stderr}")


def experiment(name, output, env, *, smoke=False):
    config = "simulation_smoke" if smoke and name == "simulation" else CONFIGS[name]
    args = [sys.executable, "-m", "statxai.cli", name, f"configs/{config}.yaml", output]
    if smoke and name in ("pilot", "biomedical"):
        args.extend(["--refits", "5" if name == "pilot" else "2"])
    subprocess.run(args, check=True, env=env)


def render(inputs, output, env):
    subprocess.run(
        [
            sys.executable,
            "-m",
            "statxai.visualization",
            "--results",
            inputs,
            "--output",
            output,
        ],
        check=True,
        env=env,
    )
