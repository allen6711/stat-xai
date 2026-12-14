import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "imports",
    [
        "import xgboost, sklearn",
        "import statxai, matplotlib, numpy, pandas, scipy, shap, sklearn, "
        "threadpoolctl, xgboost, yaml",
    ],
    ids=["xgboost-first", "full-environment"],
)
def test_package_and_dependency_imports(monkeypatch, imports):
    cache_dir = Path.cwd() / ".cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_dir))
    monkeypatch.setenv("MPLCONFIGDIR", str(cache_dir / "matplotlib"))

    if sys.platform == "darwin":
        # The macOS loader reads the library search path at process startup.
        library_dir = Path(sysconfig.get_path("platlib")) / "sklearn" / ".dylibs"
        monkeypatch.setenv("DYLD_FALLBACK_LIBRARY_PATH", str(library_dir))

    subprocess.run([sys.executable, "-c", imports], check=True)
