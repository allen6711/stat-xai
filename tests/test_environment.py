import subprocess
import sys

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
def test_package_and_dependency_imports(scientific_environment, imports):
    subprocess.run([sys.executable, "-c", imports], check=True)
