"""Interventional Shapley contributions on the class-1 log-odds scale."""

import numpy as np


def linear_shapley(x_eval, background_mean, intercept, coefficients):
    """Use the original training mean, even when the fitted scaler changes."""
    baseline = intercept + background_mean @ coefficients
    contributions = (x_eval - background_mean) * coefficients
    return float(baseline), contributions


def global_importance(contributions):
    return np.abs(contributions).mean(axis=0)
