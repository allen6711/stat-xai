"""Prediction quality and agreement with the reference feature ranking."""

import numpy as np
from scipy.stats import kendalltau, spearmanr


def prediction_metrics(labels, probabilities):
    from sklearn.metrics import log_loss, roc_auc_score

    labels, probabilities = np.asarray(labels), np.asarray(probabilities)
    if (
        labels.ndim != 1
        or labels.shape != probabilities.shape
        or not np.array_equal(np.unique(labels), [0, 1])
        or not np.isfinite(probabilities).all()
        or np.any((probabilities < 0) | (probabilities > 1))
    ):
        raise ValueError("Expected both classes 0 and 1 and one probability per case")
    return {
        "auroc": float(roc_auc_score(labels, probabilities)),
        "log_loss": float(log_loss(labels, probabilities)),
    }


def top_k(values, k):
    scores = np.asarray(values, dtype=float)
    if (
        scores.ndim != 1
        or not np.isfinite(scores).all()
        or isinstance(k, bool)
        or not isinstance(k, (int, np.integer))
        or not 1 <= k <= scores.size
    ):
        raise ValueError("Expected a finite score vector and k within its length")
    # At a tied cutoff, keep the original feature order.
    return np.argsort(-scores, kind="stable")[:k]


def compare_rankings(reference, refit, ks):
    reference = np.asarray(reference, dtype=float)
    refit = np.asarray(refit, dtype=float)
    if reference.ndim != 1 or reference.shape != refit.shape or reference.size < 2:
        raise ValueError("Expected two matching feature vectors of length at least two")
    if not (np.isfinite(reference).all() and np.isfinite(refit).all()):
        raise ValueError("Feature scores must be finite")

    # Correlations are undefined for constant scores. Preserve ties for both statistics.
    metrics = {"spearman": None, "kendall": None}
    if np.ptp(reference) and np.ptp(refit):
        metrics["spearman"] = float(spearmanr(reference, refit).statistic)
        metrics["kendall"] = float(kendalltau(reference, refit, variant="b").statistic)
    for k in ks:
        original = set(top_k(reference, k))
        selected = set(top_k(refit, k))
        metrics[f"jaccard_{k}"] = len(original & selected) / len(original | selected)
        metrics[f"exact_{k}"] = int(original == selected)
    return metrics


def summarize(values):
    sample = np.array([value for value in values if value is not None], dtype=float)
    if not np.isfinite(sample).all():
        raise ValueError("Cannot summarize non-finite observations")
    n = sample.size
    lower, upper = np.quantile(sample, [0.025, 0.975]).tolist() if n else (None, None)
    return {
        "n": n,
        "mean": float(sample.mean()) if n else None,
        "sd": float(sample.std(ddof=1)) if n > 1 else None,
        "q025": lower,
        "q975": upper,
    }


def feature_summaries(names, reference, refits, ks, method="shapley"):
    matrix = np.asarray(refits)
    if (
        np.shape(reference) != (len(names),)
        or matrix.ndim != 2
        or not matrix.size
        or matrix.shape[1] != len(names)
        or not np.isfinite(reference).all()
    ):
        raise ValueError("Expected aligned feature names, reference and refit vectors")
    features = [
        {
            "feature": name,
            "method": method,
            "reference": reference[j],
            **summarize(matrix[:, j]),
        }
        for j, name in enumerate(names)
    ]
    for k in ks:
        counts = np.zeros(len(names), dtype=int)
        for scores in matrix:
            counts[top_k(scores, k)] += 1
        for feature, count in zip(features, counts.tolist(), strict=True):
            feature[f"frequency_{k}"] = count / len(matrix)
    return features
