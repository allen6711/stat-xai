import pytest

from statxai.runtime import environment


@pytest.fixture(scope="session")
def loader_environment():
    return environment()


@pytest.fixture
def scientific_environment(monkeypatch, loader_environment):
    for key in ("MPLCONFIGDIR", "XDG_CACHE_HOME", "MPLBACKEND", "DYLD_FALLBACK_LIBRARY_PATH"):
        if key in loader_environment:
            monkeypatch.setenv(key, loader_environment[key])
