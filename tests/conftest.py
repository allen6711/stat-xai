import sys
import sysconfig
from pathlib import Path

import pytest


@pytest.fixture
def scientific_environment(monkeypatch):
    cache_dir = Path.cwd() / ".cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_dir))
    monkeypatch.setenv("MPLCONFIGDIR", str(cache_dir / "matplotlib"))

    if sys.platform == "darwin":
        # The macOS loader reads the library search path at process startup.
        library_dir = Path(sysconfig.get_path("platlib")) / "sklearn" / ".dylibs"
        monkeypatch.setenv("DYLD_FALLBACK_LIBRARY_PATH", str(library_dir))
