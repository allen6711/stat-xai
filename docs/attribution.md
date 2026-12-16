# Feature attribution on a fixed evaluation set

All models predict the probability of class 1 (benign). The
[integration configuration](../configs/attribution.yaml) pairs the original
fit and three training resamples across models. Both trees use 64 estimators
and one CPU thread. The evaluation rows and attribution background remain
fixed. NumPy seed 700 selects 16 distinct original training rows as donors.
Each loss method resets its own random generator to seed 901 for every fit.

## Interventional Shapley values

For a coalition, retain the observed features and integrate the missing
coordinates over background rows. Global importance averages the absolute
local contribution over evaluation cases. The baseline is the mean model
output on the background, measured on the same scale as the contributions.

| Model | Output explained | Background |
| --- | --- | --- |
| Standardized logistic regression | Benign log-odds | All original training cases |
| Random forest | Probability of class 1 | 16 donors |
| XGBoost | Raw margin before the sigmoid | 16 donors |

For logistic regression, the raw-scale coefficient times the deviation from
the original training mean gives the exact contribution. For trees,
[TreeExplainer](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html)
uses interventional perturbation with raw output. The forest exposes two
class columns. We select column 1. Every fit checks the baseline and
reconstructs every evaluation output independently of SHAP's own check.

In forest refit 3, evaluation row 66 (zero-based) has mean texture 20.2.
The stored split is 20.199999809265137. Rounding it up to float32 gives
20.200000762939453, equal to the float32 input. SHAP 0.49.1 then routed
that case differently from scikit-learn, changing the reconstruction by
about 1/64. For upward-rounded splits only, the explainer now uses the
preceding float32 value. This preserves the fitted tree's comparison of
float32 inputs to double thresholds. The fitted forest stays unchanged.
The largest absolute reconstruction error on that refit fell to 1.55 × 10⁻⁸.

## Loss-based importance

For binary label y and benign probability p, the case loss in nats is
−y log(p) − (1−y) log(1−p). Both methods clip probabilities to
[10⁻¹⁵, 1−10⁻¹⁵] in double precision. The separate predictive log-loss
metric uses scikit-learn with each estimator's native probability dtype.

**Permutation.** Shuffle one feature across evaluation rows, keeping the
other columns fixed. Average the 12 increases relative to the unshuffled
loss. A negative value means shuffling decreased the observed loss.

**Marginal SAGE.** For each case and subset S, take the observed values in
S and jointly fill the remaining coordinates from each donor. Average the
16 predicted probabilities **before** computing the case loss. Let R(S) be
the mean of these losses. SAGE allocates the game v(S) = R(∅) − R(S).

For each case, sample eight independent uniform feature orderings. Add the
observed values in order and credit each feature with the signed reduction
in case loss. Average across orders and cases. The path sums telescope,
so the scores must sum to R(∅) − R(all features). This check alone cannot
verify individual allocations.

The [nonlinear two-feature test](../tests/test_loss_methods.py) enumerates
all four coalitions and both possible orders. With 50,000 sampled orders
per case, the maximum absolute error was 0.0000621 nats, about 0.40 Monte
Carlo standard errors. For each feature, the per-case order variance is
one quarter of the squared difference between its two possible credits.
With n cases, m orders per case and per-case variances σᵢ², the standard
error of the mean is √(Σᵢ σᵢ² / m) / n.

These marginal replacements preserve dependence among jointly replaced
features but can break dependence with retained features. Compare rankings
across methods because the scores measure different quantities.

The definitions follow [Lundberg and Lee](https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html)
and [Covert et al., Appendix D.2](https://arxiv.org/pdf/2004.00668).
The earlier StatXAI implementation supplied the sampling conventions and
the forest threshold correction. The current [attribution implementation](../src/statxai/attribution.py)
and [provenance statement](../reports/technical_report.md#112-provenance-and-assistance)
record the implementation and its development context.
