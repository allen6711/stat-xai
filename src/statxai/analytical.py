"""Interventional and conditional Shapley values for f(x) = x1 under Gaussian dependence."""

import numpy as np

from .validation import validate_analytical, validate_rho


def attributions(x1, x2, rho):
    """Return the two games' signed allocations in (X1, X2) column order."""
    validate_rho(rho)
    x1, x2 = np.asarray(x1), np.asarray(x2)
    if x1.ndim != 1 or x1.shape != x2.shape or not x1.size:
        raise ValueError("Expected matching, nonempty observation vectors")
    if any(x.dtype.kind not in "iuf" or not np.isfinite(x).all() for x in (x1, x2)):
        raise ValueError("Observations must be finite real numbers")
    x1, x2 = x1.astype(float, copy=False), x2.astype(float, copy=False)
    # X2 informs the conditional game only when it enters before X1.
    with np.errstate(over="raise", invalid="raise"):
        share = rho * x2 / 2
        interventional = np.column_stack((x1, np.zeros_like(x1)))
        conditional = np.column_stack((x1 - share, share))
    if not np.isfinite(interventional).all() or not np.isfinite(conditional).all():
        raise ArithmeticError("Nonfinite Shapley allocation")
    return interventional, conditional


def _efficiency_error(values, x1):
    error = np.abs(values.sum(axis=1) - x1)
    # Allow rounding in subtraction and addition, including cancellation near zero.
    scale = np.maximum(1.0, np.abs(values).sum(axis=1))
    if not np.all(error <= 4 * np.finfo(float).eps * scale):
        raise ArithmeticError("Local Shapley efficiency failed")
    return float(error.max())


def benchmark(config):
    """Compare population and sampled magnitudes, with independent pairs within each setting."""
    validate_analytical(config)
    draws = config["draws"]
    streams = np.random.SeedSequence(config["seed"]).spawn(len(config["rho"]))
    rows, diagnostics = [], []
    for rho, stream in zip(config["rho"], streams, strict=True):
        x1, z = np.random.default_rng(stream).standard_normal((2, draws))
        x2 = rho * x1 + np.sqrt(1 - rho**2) * z
        interventional, conditional = attributions(x1, x2, rho)
        if np.any(interventional[:, 1] != 0) or not np.array_equal(
            conditional[:, 1], rho * x2 / 2
        ):
            raise ArithmeticError("Incorrect second-feature allocation")

        absolute = np.abs(conditional[:, 1])
        estimate = float(absolute.mean())
        theory = float(abs(rho) / np.sqrt(2 * np.pi))
        mcse = float(absolute.std(ddof=1) / np.sqrt(draws))
        rows.append(
            {
                "rho": rho,
                "interventional": float(np.abs(interventional[:, 1]).mean()),
                "conditional": estimate,
                "theory": theory,
                "mcse": mcse,
            }
        )
        diagnostics.append(
            {
                "rho": rho,
                "empirical_rho": float(np.corrcoef(x1, x2)[0, 1]),
                "means": [float(x.mean()) for x in (x1, x2)],
                "sample_sds": [float(x.std(ddof=1)) for x in (x1, x2)],
                "max_interventional_error": _efficiency_error(interventional, x1),
                "max_conditional_error": _efficiency_error(conditional, x1),
                "x1_interventional": float(np.abs(interventional[:, 0]).mean()),
                "x1_interventional_theory": float(np.sqrt(2 / np.pi)),
                "x1_conditional": float(np.abs(conditional[:, 0]).mean()),
                "x1_conditional_theory": float(
                    np.sqrt(2 / np.pi) * np.sqrt(1 - 3 * rho**2 / 4)
                ),
                "mcse_theory": float(abs(rho) / (2 * np.sqrt(draws)) * np.sqrt(1 - 2 / np.pi)),
                "z_mc": (estimate - theory) / mcse if mcse else None,
            }
        )
    return {"completed": len(rows), "rows": rows, "diagnostics": diagnostics}
