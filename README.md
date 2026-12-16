# StatXAI

[![StatXAI validation](https://github.com/allen6711/stat-xai/actions/workflows/ci.yml/badge.svg)](https://github.com/allen6711/stat-xai/actions/workflows/ci.yml)
[![Cross-platform scientific sensitivity](https://github.com/allen6711/stat-xai/actions/workflows/cross-platform.yml/badge.svg)](https://github.com/allen6711/stat-xai/actions/workflows/cross-platform.yml)

Does high predictive performance imply stable feature importance? In biomedical
data, several measurements may carry similar information. A model could rank
patients consistently while changing which measurements it credits.

**[Read the technical report](reports/technical_report.md)** ·
[Statistical estimands](docs/statistical_estimands.md) ·
[Limitations](docs/limitations.md)

## Logistic regression pilot

Across 100 bootstrap refits, AUROC ranged from 0.993711 to 0.998742, yet only
**7 refits recovered the original top five features**. Refits 9 and 19 both
had AUROC 0.996226. Refit 9 retained all five features and refit 19 retained
only `radius error`. The 100 refits produced 69 distinct top-five sets.

![Pilot refits with equal AUROC but different feature rankings and top-five overlap](reports/figures/discrimination.png)

| Measure | Original fit | Refit mean | Refit SD |
| --- | ---: | ---: | ---: |
| AUROC | 0.997694 | 0.996675 | 0.000916 |
| Binary log loss | 0.067869 | 0.075023 | 0.007655 |
| Spearman correlation with original | — | 0.792111 | 0.091048 |
| Kendall tau-b with original | — | 0.621885 | 0.092623 |

| Top k | Mean Jaccard similarity | Exact set agreement |
| ---: | ---: | ---: |
| 3 | 0.420000 | 8/100 |
| 5 | 0.517778 | 7/100 |
| 10 | 0.609789 | 1/100 |

Among the original top five, selection frequencies ranged from 54% for
`worst area` to 83% for `radius error`. These results describe sensitivity
to retraining on one fixed split. They do not establish population coverage
or the clinical relevance of any feature.

### Pilot protocol

The [pilot configuration](configs/pilot.yaml) uses scikit-learn's Wisconsin
Diagnostic Breast Cancer data with 569 cases and 30 features. A stratified
75/25 split (seed 42) gives 426 training cases and 143 evaluation cases.
Class 1 denotes benign cases, with 267 in training and 90 in evaluation.

Fit 0 uses all training cases. Each refit draws 426 training rows with
replacement using NumPy's `default_rng(2026)`. Each fit estimates a fresh
`StandardScaler` and L2 logistic regression (`C=1.0`, `lbfgs`, 2,000 iterations
maximum, seed 42). All fits use the same evaluation cases.

For feature j, divide the standardized coefficient by that fit's scale to
obtain βⱼ. The interventional Shapley contribution to benign log-odds is
φⱼ(x) = βⱼ(xⱼ − μⱼ), where μⱼ is the **original training mean** throughout.
Importance is the evaluation mean of |φⱼ(x)|. For every case, the baseline
log-odds at μ plus the contributions must recover the fitted log-odds.

Spearman uses average ranks for ties and Kendall tau-b adjusts for ties.
Top-k sets break ties by dataset feature order. Jaccard similarity divides
intersection size by union size. Selection frequency is the fraction of
refits that include a feature in the top k. All summaries exclude fit 0
and use sample SD.

## Attribution methods

The [paired WDBC check](configs/attribution.yaml) fits logistic regression,
a random forest and XGBoost. Each model uses the same evaluation cases and
three bootstrap draws. This small run checks the implementation.

| Method | Global score |
| --- | --- |
| Interventional Shapley | Mean absolute contribution to benign log-odds (logistic), benign probability (forest) or raw margin (XGBoost) |
| Marginal permutation | Mean increase in held-out log loss over 12 shuffles of one feature |
| Marginal SAGE | Share of the reduction in log loss estimated with eight feature orderings per case |

Both loss measures retain negative scores. Cross-method comparisons use
rank correlation and top-k overlap. See the [definitions and numerical checks](docs/attribution.md)
for background sampling, output scales and the forest threshold correction.

## Biomedical sensitivity experiment

On the original split, logistic regression averaged **0.996782 AUROC** across
20 refits but recovered the reference Shapley top five only **once**. Mean
top-five Jaccard similarity was 0.462103 for logistic regression, 0.816667
for the forest and 0.560119 for XGBoost. AUROC measures how predictions order
cases. Correlated measurements can exchange credit while that ordering
changes little.

The [biomedical protocol](configs/biomedical.yaml) keeps all 143 evaluation
cases in order. Each condition has its own reference fit per model.

- **Original** uses all 426 training cases and 30 features.
- **Subsample** selects 200 training cases once by stratified sampling
  (seed 808) to examine sensitivity to less training data. Mean Shapley
  top-five overlap rose to 0.850000 for the forest and fell to 0.541071
  for XGBoost. The direction varied across models.
- **Injected** adds a competing measurement of `worst radius` to the original
  30 features. Standardize with the training mean and population SD, then
  add the column 0.9z + √(1 − 0.9²)ε. Independent standard normal draws use
  seed 303, training first. The observed Pearson correlations were 0.899442
  in training and 0.902856 in evaluation. XGBoost's mean Shapley top-five
  overlap fell to 0.455357, with no exact matches.

Within each condition, models share 20 ordinary bootstrap draws of the
condition's training size (seed 2026). Pairing holds the sampled cases
constant across models. The original logistic draws overlap the first 20
pilot refits and are analyzed separately. The training mean for logistic
Shapley and the 16 donors for tree Shapley and SAGE (seed 700) stay fixed
within each condition.
The reduced sample supplies its own mean and donors. Training correlations
with |r| ≥ 0.85 are recorded once per unordered pair.

Permutation and SAGE restart at seed 901 for every fit. On the three
original reference fits, seeds 902–906 vary only the attribution sampling.
For logistic SAGE the mean Spearman correlation with seed 901 was 0.995,
yet only one of five controls reproduced its top five. These controls
measure numerical sensitivity and are excluded from refit summaries.
Shapley credits model outputs, permutation measures loss after shuffling,
and SAGE allocates loss reductions across subsets. Their rankings can
differ even for the same model.

The [archive](results/biomedical/run.json) contains 9 reference fits and
180 refits, yielding 17,199 scores in 567 vectors and 900 scores in 30
fixed-fit control vectors. The [full replay](docs/validation.md) reproduced
these archived scientific values exactly on the local reference environment. These descriptive results
condition on one split and one reduced sample. The 2.5th and 97.5th
percentiles describe the observed refits. They have no established confidence
coverage and support no causal or clinical interpretation.

## Monte Carlo simulation

With 200 training observations and no interaction, raising the correlation
between a signal and its proxy from 0 to 0.9 **more than doubled the proxy's
mean attribution**, from 0.128639 to 0.263106 log-odds. Mean bootstrap AUROC
changed from 0.814469 to 0.814086. The proxy shares information with the
signal without appearing in the outcome equation. The increase was not
monotone. At correlation 0.3 the mean first fell to 0.109793.

![Reference proxy attribution by correlation, interaction and training size](reports/figures/proxy.png)

The [full design](configs/simulation_full.yaml) crosses three training sizes,
four correlations and two interaction conditions. Each of the 24 settings
has 100 independent datasets, each with 500 evaluation rows and ten paired
comparisons of a bootstrap refit with its reference model. All fits use
main-effects logistic regression. An interaction in the generating logit
makes that model misspecified.

The [dataset rows](results/simulation/datasets.csv) and
[setting summaries](results/simulation/settings.csv) contain 39,936
non-key scientific metric values, all reproduced exactly in the documented
local strict replay.
See the [simulation protocol](docs/simulation.md) for the seed hierarchy,
Monte Carlo standard errors, checkpoint recovery and interpretation.

## Analytical Gaussian benchmark

Can an unused feature receive credit? Fix the prediction at X₁ and let X₂
be a correlated standard normal feature. Interventional Shapley gives X₂
zero credit for every observation. Conditional Shapley gives it ρX₂/2
because observing X₂ first informs the expected value of X₁.

At ρ = 0.9 the mean absolute conditional attribution was 0.359946
(MCSE 0.000608), compared with the population value 0.359048. All seven
settings used 200,000 independent pairs each. The difference between games
arises with the function held fixed, without any retraining.
See the [derivation](docs/analytical.md) and [verified archive](results/analytical/run.json).

![Conditional magnitude for the unused feature rises with absolute correlation while interventional credit stays zero](reports/figures/analytical.png)

## Results and figures

The [reporting guide](docs/results.md) explains how the archived experiments
produce seven tables and eight figures without retraining.

| Study | Figures |
| --- | --- |
| WDBC pilot | [Discrimination and rankings](reports/figures/discrimination.png) · [Importance distributions](reports/figures/importance.png) · [Selection frequencies](reports/figures/frequency.png) |
| Model and method comparisons | [Rank correlations](reports/figures/rank_matrix.png) · [Attribution runtimes](reports/figures/runtime.png) |
| Simulation | [Proxy attribution](reports/figures/proxy.png) · [Training size](reports/figures/sample_size.png) |
| Analytical benchmark | [Two Shapley games](reports/figures/analytical.png) |

Browse the [pilot](reports/tables/pilot.csv),
[biomedical summaries](reports/tables/biomedical.csv),
[feature summaries](reports/tables/features.csv),
[fixed-fit controls](reports/tables/fixed_fit.csv),
[method pairs](reports/tables/method_pairs.csv),
[rank correlations](reports/tables/rank_correlations.csv) and
[simulation means and MCSEs](reports/tables/simulation.csv).

To render a separate copy, run
`uv run python -m statxai.visualization --output scratch/report-check`.

## Reproducibility status

[Standard validation](.github/workflows/ci.yml) covers the software suite,
which passed on Ubuntu and macOS, plus a full macOS replay. The local
reference Mac matched the archived scientific values exactly. Hosted macOS
needed the documented roundoff allowances.

The [strict Ubuntu diagnostic](.github/workflows/cross-platform.yml) has
its own badge. In Stage 9.1 [standard validation passed](https://github.com/allen6711/stat-xai/actions/runs/49681125702).
The [Ubuntu replay](https://github.com/allen6711/stat-xai/actions/runs/49681125826)
completed the experiments but failed strict comparison. Four forest fits
chose different splits with equal Gini scores. Nine attribution rankings
changed, with no change in the observed top-3, top-5 or top-10 sets.

### Reproduce

Use a full Git checkout, Python 3.12, uv and Make. The numerical
dependencies are pinned in [uv.lock](uv.lock).

```sh
make install
make check
make verify-integrity
make verify-replay OUT=scratch/full-reproduction
```

Choose a new output directory for each replay. Use `make smoke` for a
shorter integration check. See the [reproduction guide](docs/reproducibility.md)
for installation, platform evidence and release criteria, and the
[validation guide](docs/validation.md) for statistical checks.

For direct CLI runs, supply a configuration and fresh destination. The
writer refuses to replace any existing `run.json`. Invalid settings or a
convergence failure stop the experiment before it publishes the archive.
Replicate 0 identifies the original fit in WDBC records. In the simulation,
each setting and zero-based repeat identify an independent dataset.

The [verified archive](results/pilot/run.json) retains the source hashes
and timing of the initial study. Compare the records, feature summaries
and aggregate statistics when reproducing it after code changes.
Each record contains the sampled dataset indices, original-scale coefficients,
prediction metrics and a 30-element `methods.shapley.values` vector in
`names` order. The file also includes the fixed background means, evaluation
indices, feature summaries, configuration and execution metadata.

### Run the paired check and biomedical experiment

The Make targets probe XGBoost and select a working OpenMP runtime
before launching Python. The logistic pilot runs without XGBoost.

```sh
make reproduce-methods reproduce-biomedical OUT=scratch/reproduction
```

In `scratch/reproduction/methods/run.json`, each entry under `models` contains its own
records and refit summaries. Each record includes pairwise `rank_agreement`.
Biomedical runs require a new or empty directory. The runner writes nine
condition-model files and three training-correlation files, reads them back
and publishes `run.json` last. Each model file separates fit and prediction
time from time spent on each attribution method.

## Scope and provenance

The [study limitations](docs/limitations.md) include one biomedical split,
fixed evaluation cases and donors, and a narrow simulation family. These
results do not establish population confidence coverage or clinical utility.
The [report references](reports/technical_report.md#12-references) identify
the dataset and primary literature. This project reproduces and extends an
earlier StatXAI implementation; its known results informed the development
checks. The [provenance statement](reports/technical_report.md#112-provenance-and-assistance)
records the source baseline and development assistance. OpenAI Codex assisted
with development, execution, verification and writing. See the
[proposed release notes](CHANGELOG.md).
