# Limits on interpretation

## Biomedical evidence

The [WDBC study](../reports/technical_report.md#71-biomedical-data-and-refitting) uses one dataset, one stratified split and 143 evaluation cases. All refits reuse those cases. Discrimination on that cohort cannot establish external performance, calibration, sensitivity at a clinical threshold or transportability to other populations. No external clinical validation, clinical utility study or deployment assessment was conducted. Neither the rankings nor the injected feature identify causal effects or establish biomarkers.

Only 20 refits inform each model–condition comparison. A single additional exact recovery changes a proportion by five percentage points. The original logistic comparison overlaps the 100-refit pilot. Its results provide no independent replication of that pilot. One stratified subset confounds sample size with composition. One injected proxy realization also changes the dimension and the candidates available to tree splits. Neither contrast isolates one causal mechanism.

## Attribution and sampling

The training procedure fixes regularization, hyperparameters and learner seeds. Tuning, model selection and learner randomness could change the result. The evaluation rows, original training means and selected background donors remain fixed within a condition. Consequently, the [refit distribution](statistical_estimands.md) omits evaluation- and background-sampling variability. Its percentiles have no established population confidence coverage.

Sixteen donors approximate a larger background. Twelve shuffles per feature and eight SAGE orders per case leave Monte Carlo error. Five additional seeds on the original fits examine only variation from shuffles and orders. Marginal replacements can produce unusual combinations of dependent measurements. A tie crossing the selection boundary is resolved by input order. Stable selection alone cannot establish relevance, and individual scores need not describe the value of a group.

## Synthetic and computational scope

The [simulation](simulation.md) uses one Gaussian family and regularized main-effects logistic regression. Adding a product term to the generating logit changes the outcome distribution as well as the adequacy of the fitted family. The [analytical example](analytical.md) fixes a two-input function. Its exact identities do not quantify refitting variability in larger models.

The [tested stack](reproducibility.md) is version-specific. Hosted macOS required narrowly scoped floating-point allowances. Ubuntu strict replay exposed four forests with different choices among mathematically tied splits and nine changed feature rankings. The native cause remains unresolved. Preserved top-k sets in these runs cannot guarantee invariance in other data, builds or environments. Runtime and raster bytes can also vary.

The [initial pilot](../results/pilot/run.json) records eight source hashes without a Git revision. Replaying the numerical results cannot recover its entire historical implementation. The [validation record](validation.md#integrity-and-provenance) documents the available source evidence. Automated validation supplies no independent scientific peer review or evidence of individual authorship.
