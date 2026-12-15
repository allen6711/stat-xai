from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit

from statxai.bootstrap import evaluate
from statxai.generator import dataset_seeds, design, generate
from statxai.io import load_config

CONFIGS = Path(__file__).parents[1] / "configs"


@pytest.fixture
def config():
    return load_config(CONFIGS / "simulation_smoke.yaml")


def test_factorial_order_and_protocol(config):
    full = load_config(CONFIGS / "simulation_full.yaml")
    assert {
        **full,
        "seed": 90319,
        "sizes": [200, 1000],
        "correlations": [0.0, 0.9],
        "repetitions": 2,
        "workers": 1,
    } == config
    assert full["seed"] == 40319 and full["workers"] == 4
    assert (
        full["models"]["logistic"] == load_config(CONFIGS / "pilot.yaml")["models"]["logistic"]
    )
    assert design(full) == [
        (n, rho, active)
        for n in (200, 500, 1000)
        for rho in (0, 0.3, 0.6, 0.9)
        for active in (False, True)
    ]
    reversed_axes = {**config, "sizes": [1000, 200], "interactions": [True, False]}
    assert design(reversed_axes)[:2] == [(1000, 0.0, True), (1000, 0.0, False)]


@pytest.mark.parametrize("rho,active", [(0.0, False), (0.9, True), (-1.0, True)])
def test_generation_in_draw_order(config, rho, active):
    sample = generate(200, rho, active, config, np.random.default_rng(627))
    assert sample.feature_names == [
        "signal_1",
        "signal_2",
        "signal_3",
        "proxy",
        *[f"noise_{i}" for i in range(1, 9)],
    ]
    assert sample.x_train.shape == (200, 12)
    assert sample.x_eval.shape == (500, 12)
    assert sample.classes == ("negative", "positive")
    np.testing.assert_array_equal(sample.train_indices, np.arange(200))
    np.testing.assert_array_equal(sample.eval_indices, np.arange(200, 700))
    rng = np.random.default_rng(627)
    raw = rng.standard_normal((700, 12))
    x = np.vstack([sample.x_train, sample.x_eval])
    np.testing.assert_array_equal(x[:, :3], raw[:, :3])
    np.testing.assert_array_equal(x[:, 4:], raw[:, 4:])
    np.testing.assert_array_equal(x[:, 3], rho * raw[:, 0] + np.sqrt(1 - rho**2) * raw[:, 3])
    eta = -0.2 + 1.4 * raw[:, 0] - raw[:, 1] + 0.75 * raw[:, 2]
    if active:
        eta += 1.2 * raw[:, 0] * raw[:, 1]
    labels = np.r_[sample.y_train, sample.y_eval]
    np.testing.assert_array_equal(labels, rng.binomial(1, expit(eta)))
    assert set(labels) == {0, 1}


def test_proxy_has_no_direct_outcome_term(config):
    def draw(rho):
        return generate(200, rho, False, config, np.random.default_rng(42))

    independent, correlated = draw(0), draw(0.9)
    assert not np.array_equal(independent.x_train[:, 3], correlated.x_train[:, 3])
    np.testing.assert_array_equal(independent.y_train, correlated.y_train)
    np.testing.assert_array_equal(independent.y_eval, correlated.y_eval)


def test_seed_hierarchy_and_fixed_background(config):
    dgp, bootstrap = dataset_seeds(40319, 5, 12)
    expected_dgp, expected_boot = np.random.SeedSequence([40319, 5, 12]).spawn(2)
    np.testing.assert_array_equal(dgp.generate_state(8), expected_dgp.generate_state(8))
    assert dgp.spawn_key == (0,) and expected_boot.spawn_key == (1,)
    assert bootstrap == int(expected_boot.generate_state(1, dtype=np.uint64)[0])
    assert bootstrap != dataset_seeds(40319, 5, 13)[1]
    sample = generate(200, 0.9, True, config, np.random.default_rng(dgp))
    run = evaluate(sample, {**config, "refits": 2}, bootstrap_seed=bootstrap)
    assert run["classes"] == ["negative", "positive"]
    assert run["dataset"] == "Gaussian simulation"
    assert run["eval_indices"] == list(range(200, 700))
    mean = sample.x_train.mean(axis=0)
    np.testing.assert_array_equal(run["background_mean"], mean)
    rng = np.random.default_rng(bootstrap)
    for i, row in enumerate(run["records"]):
        indices = rng.integers(0, 200, size=200) if i else np.arange(200)
        np.testing.assert_array_equal(row["train_indices"], indices)
        assert len(row["coefficients"]) == 12
        shapley = row["methods"]["shapley"]
        assert shapley["baseline"] == pytest.approx(
            row["intercept"] + mean @ row["coefficients"]
        )
        assert shapley["max_additivity_error"] < 1e-10


@pytest.mark.parametrize(
    "key,value",
    [
        ("sizes", []),
        ("sizes", [1]),
        ("sizes", [100, 100]),
        ("sizes", [True]),
        ("sizes", [50.5]),
        ("correlations", []),
        ("correlations", [0.3, 0.3]),
        ("correlations", [True]),
        ("correlations", [float("nan")]),
        ("correlations", [1.1]),
        ("interactions", [False, False]),
        ("interactions", [0, 1]),
        ("interactions", []),
        ("repetitions", False),
        ("workers", 0),
        ("test_size", 1),
        ("refits", 0),
        ("noise", 0),
        ("noise", 1.5),
        ("seed", -1),
        ("seed", True),
        ("model_seed", 2**32),
        ("effects", [1, 2]),
        ("effects", [1, 2, False]),
        ("effects", [1, 2, float("inf")]),
        ("intercept", True),
        ("interaction", float("nan")),
        ("k", [13]),
        ("k", [True]),
        ("k", [3, 3]),
        ("methods", ["permutation"]),
        ("models", {"forest": {}}),
        ("background", "refit"),
        ("bootstrap_seed", 42),
    ],
)
def test_invalid_simulation_settings(config, key, value):
    with pytest.raises(ValueError):
        design({**config, key: value})


def test_top_k_uses_generated_dimensions(config):
    with pytest.raises(ValueError, match="k must"):
        design({**config, "noise": 2})
    assert design({**config, "noise": 2, "k": [6]})
