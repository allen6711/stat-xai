# StatXAI

Does high predictive performance imply stable feature importance? In biomedical
data, several measurements may carry similar information. A model could rank
patients consistently while changing which measurements it credits.

## Logistic regression pilot

Across 100 bootstrap refits, AUROC ranged from 0.993711 to 0.998742, yet only
**7 refits recovered the original top five features**. Refits 9 and 19 both
had AUROC 0.996226. Refit 9 retained all five features and refit 19 retained
only `radius error`. The 100 refits produced 69 distinct top-five sets.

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

## Reproduce

Use Python 3.12 and uv from the project root. The dependency versions follow
the [reference project](https://github.com/allen6711/statxai).

```sh
uv sync --locked
uv pip check
uv run ruff check .
uv run ruff format --check .
uv run pytest
uv run python -m statxai.cli pilot configs/pilot.yaml scratch/pilot-five --refits 5
uv run python -m statxai.cli pilot configs/pilot.yaml scratch/pilot-full
```

Provide the configuration and a fresh output directory for each run. The
writer refuses to replace any existing `run.json`. Invalid settings or a
convergence failure stop the experiment before it saves results. Replicate
0 identifies the original fit.

The [verified archive](results/pilot/run.json) retains the source hashes
and timing of the initial study. Compare the records, feature summaries
and aggregate statistics when reproducing it after code changes.
Each record contains the sampled dataset indices, original-scale coefficients,
prediction metrics and a 30-element `methods.shapley.values` vector in
`names` order. The file also includes the fixed background means, evaluation
indices, feature summaries, configuration and execution metadata.

### Run all nine combinations

The logistic pilot runs without XGBoost. On the tested Apple Silicon Mac,
XGBoost 3.0.5 cannot find `libomp.dylib` by default. The import tests use
the OpenMP runtime bundled with the pinned scikit-learn wheel. For the
paired run, set the same fallback before Python starts.

```sh
if [ "$(uname -s)" = Darwin ]; then
  export DYLD_FALLBACK_LIBRARY_PATH="$PWD/.venv/lib/python3.12/site-packages/sklearn/.dylibs"
fi
uv run python -m statxai.cli methods configs/attribution.yaml scratch/methods
```

In `scratch/methods/run.json`, each entry under `models` contains its own
records and refit summaries. Each record includes pairwise `rank_agreement`.
