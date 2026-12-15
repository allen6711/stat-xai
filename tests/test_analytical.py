import hashlib
import json
from itertools import permutations
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.stats import halfnorm

from statxai import analytical
from statxai.analytical import attributions, benchmark
from statxai.cli import main
from statxai.io import load_config
from statxai.validation import validate_config

ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "configs/analytical.yaml"


def enumerate_orders(x1, x2, rho, conditional):
    empty, first, second, both = map(frozenset, [(), (0,), (1,), (0, 1)])
    values = {
        empty: np.zeros_like(x1),
        first: x1,
        second: rho * x2 if conditional else np.zeros_like(x1),
        both: x1,
    }
    allocations = []
    for order in permutations((0, 1)):
        previous = empty
        increments = np.empty((len(x1), 2))
        for j in order:
            current = previous | {j}
            increments[:, j] = values[current] - values[previous]
            previous = current
        allocations.append(increments)
    return np.mean(allocations, axis=0)


@pytest.mark.parametrize("rho", [-0.9, 0, 0.9])
def test_enumerated_games_and_efficiency(rho):
    x1 = np.array([1.0, -2.0, -1.0, 3.0, 0, 4.0, 0])
    x2 = np.array([2.0, -3.0, 4.0, -2.0, 1.0, 0, 0])
    marginal, conditional = attributions(x1, x2, rho)
    for game, result in ((False, marginal), (True, conditional)):
        assert result.shape == (len(x1), 2)
        expected = enumerate_orders(x1, x2, rho, game)
        np.testing.assert_allclose(result, expected, atol=1e-15, rtol=0)
        np.testing.assert_allclose(result.sum(axis=1), x1, atol=1e-15, rtol=0)
    np.testing.assert_array_equal(marginal[:, 1], 0)
    np.testing.assert_array_equal(conditional[:, 1], rho * x2 / 2)
    if rho == 0:
        np.testing.assert_array_equal(conditional, marginal)


def test_unused_feature_can_be_informative():
    marginal, conditional = attributions([1.0], [2.0], 0.9)
    np.testing.assert_array_equal(marginal, [[1.0, 0.0]])
    np.testing.assert_allclose(conditional, [[0.1, 0.9]], rtol=0, atol=1e-15)
    assert marginal.sum() == conditional.sum() == 1.0


def test_signed_cancellation_and_absolute_summaries():
    x1 = np.zeros(2)
    _, values = attributions(x1, [-2, 2], -0.6)
    np.testing.assert_array_equal(values.mean(axis=0), [0, 0])
    np.testing.assert_allclose(np.abs(values).mean(axis=0), [0.6, 0.6])
    assert np.abs(values).mean(axis=0).sum() > np.abs(x1).mean()


@pytest.mark.parametrize("rho", [-1, 1])
def test_singular_gaussian_on_its_support(rho):
    x1 = np.array([-3, 0, 2])
    marginal, conditional = attributions(x1, rho * x1, rho)
    np.testing.assert_array_equal(marginal[:, 1], 0)
    np.testing.assert_array_equal(conditional, np.column_stack((x1 / 2, x1 / 2)))


def test_stream_assignment_and_sample_mcse():
    config = {"seed": 7, "rho": [0.6, 0, -0.9], "draws": 37}
    result = benchmark(config)
    assert result == benchmark(config)
    for index, rho in enumerate(config["rho"]):
        stream = np.random.SeedSequence(7, spawn_key=(index,))
        rng = np.random.default_rng(stream)
        # Two consecutive vector draws detect a transposed (draws, 2) implementation.
        x1 = rng.standard_normal(37)
        x2 = rho * x1 + np.sqrt(1 - rho**2) * rng.standard_normal(37)
        z = np.abs(0.5 * rho * x2)
        row = result["rows"][index]
        assert row == {
            "rho": rho,
            "interventional": 0.0,
            "conditional": z.mean(),
            "theory": abs(rho) / np.sqrt(2 * np.pi),
            "mcse": z.std(ddof=1) / np.sqrt(37),
        }
        diagnostic = result["diagnostics"][index]
        assert diagnostic["empirical_rho"] == np.corrcoef(x1, x2)[0, 1]
        if rho:
            assert diagnostic["z_mc"] == (row["conditional"] - row["theory"]) / row["mcse"]
        else:
            assert row["conditional"] == row["theory"] == row["mcse"] == 0
            assert diagnostic["z_mc"] is None and diagnostic["mcse_theory"] == 0


def test_gaussian_population_targets_and_empirical_moments():
    n = 16_384
    config = {"seed": 123, "rho": [-0.8, 0, 0.8], "draws": n}
    result = benchmark(config)
    assert result["rows"][0]["theory"] == result["rows"][2]["theory"]
    for row, d in zip(result["rows"], result["diagnostics"], strict=True):
        rho = row["rho"]
        covariance = np.array([[1, rho], [rho, 1]])
        weights = np.array([1, -rho / 2])
        x1_scale = np.sqrt(weights @ covariance @ weights)
        assert d["x1_interventional_theory"] == pytest.approx(halfnorm.mean())
        assert d["x1_conditional_theory"] == pytest.approx(x1_scale * halfnorm.mean())
        assert row["theory"] == pytest.approx(abs(rho) * halfnorm.mean() / 2)
        assert d["mcse_theory"] == pytest.approx(abs(rho) * halfnorm.std() / (2 * np.sqrt(n)))
        # Six population standard errors allow ordinary simulation variation across checks.
        assert abs(row["conditional"] - row["theory"]) <= 6 * d["mcse_theory"]
        for name, scale in (("x1_interventional", 1), ("x1_conditional", x1_scale)):
            assert abs(d[name] - d[name + "_theory"]) <= 6 * scale * halfnorm.std() / np.sqrt(n)
        assert max(map(abs, d["means"])) < 6 / np.sqrt(n)
        assert max(abs(np.square(d["sample_sds"]) - 1)) < 6 * np.sqrt(2 / (n - 1))
        assert abs(d["empirical_rho"] - rho) < 6 * (1 - rho**2) / np.sqrt(n)


@pytest.mark.parametrize(
    "x1,x2",
    [
        ([], []),
        ([1], [1, 2]),
        (1, 1),
        ([[1]], [[2]]),
        ([1], [[2]]),
        ([np.inf], [1]),
        ([0], [np.nan]),
        ([True], [1]),
        ([1j], [1]),
        (["1"], [2]),
    ],
)
def test_invalid_vectors(x1, x2):
    with pytest.raises(ValueError):
        attributions(x1, x2, 0.5)


def test_overflow_is_rejected():
    limit = np.finfo(float).max
    with pytest.raises(ArithmeticError):
        attributions([limit], [-limit], 0.9)


@pytest.mark.parametrize("rho", [True, "0.5", 1.001, -1.001, np.nan, np.inf, -np.inf])
def test_invalid_correlation(rho):
    with pytest.raises(ValueError, match="rho"):
        attributions([1], [2], rho)
    with pytest.raises(ValueError, match="rho"):
        validate_config({"seed": 0, "draws": 2, "rho": [rho]})


@pytest.mark.parametrize(
    "key,value",
    [
        ("rho", []),
        ("rho", [0, 0.0]),
        ("rho", 0.5),
        ("rho", [[0.5]]),
        ("seed", -1),
        ("seed", 0.5),
        ("seed", False),
        ("draws", 1),
        ("draws", 2.5),
        ("draws", True),
        ("refits", 2),
    ],
)
def test_invalid_configuration(key, value):
    with pytest.raises(ValueError, match=key):
        validate_config({**load_config(CONFIG), key: value})


@pytest.mark.parametrize("key", ["seed", "draws", "rho"])
def test_missing_configuration_key(key):
    config = load_config(CONFIG)
    del config[key]
    with pytest.raises(ValueError, match=key):
        validate_config(config)


@pytest.mark.parametrize("command", ["pilot", "methods", "biomedical", "simulation"])
def test_analytical_config_rejected_by_other_commands(tmp_path, command):
    with pytest.raises(SystemExit):
        main([command, str(CONFIG), str(tmp_path)])
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("name", ["pilot", "attribution", "biomedical", "simulation_smoke"])
def test_cli_rejects_unrelated_config(tmp_path, name):
    with pytest.raises(SystemExit):
        main(["analytical", str(CONFIG.with_name(name + ".yaml")), str(tmp_path)])
    assert not list(tmp_path.iterdir())


def test_cli_archive_metadata_and_protection(tmp_path):
    config = load_config(CONFIG)
    assert config == {
        "seed": 22121,
        "rho": [-0.9, -0.6, -0.3, 0, 0.3, 0.6, 0.9],
        "draws": 200000,
    }
    config["draws"] = 128
    path = tmp_path / "small.yaml"
    path.write_text(yaml.safe_dump(config))
    output = tmp_path / "archive"
    args = ["analytical", str(path), str(output)]
    with pytest.raises(SystemExit):
        main([*args, "--refits", "2"])
    assert not output.exists()
    main(args)
    archive = output / "run.json"
    original = archive.read_bytes()
    manifest = json.loads(original)
    json.dumps(manifest, allow_nan=False)
    assert manifest["config"] == config
    assert manifest["completed"] == len(manifest["rows"]) == len(manifest["diagnostics"]) == 7
    assert manifest["seconds"] > 0 and manifest["python"] and manifest["platform"]
    assert {"git_commit", "git_dirty", "started_at_utc"} <= manifest.keys()
    assert "numpy" in manifest["packages"] and "bootstrap_rng" not in manifest
    assert (
        manifest["source_sha256"]["analytical.py"]
        == hashlib.sha256(Path(analytical.__file__).read_bytes()).hexdigest()
    )
    with pytest.raises(SystemExit):
        main(args)
    assert archive.read_bytes() == original
