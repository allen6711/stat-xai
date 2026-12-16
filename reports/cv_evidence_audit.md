# CV evidence audit

These records support **project-level claims**. The project owner supplied the research brief, protocols, validation targets and read-only [reference repository](https://github.com/allen6711/statxai). OpenAI Codex assisted with interpreting those materials, software implementation, experiment execution, tests, numerical review, platform diagnostics, literature checks and drafting. The [technical report](technical_report.md) uses the development repository's own archived results.

A commit, a passing check or this audit cannot establish who originated a method, wrote a particular implementation unaided or understands it independently. No claim of sole authorship, independent scientific review, publication or personal expertise follows. Use a contribution-specific verb only for work the applicant can substantiate and explain. Follow the receiving institution's rules for attribution and disclosure of assistance.

## Reading the evidence

Run `make install` in a full checkout, then run the commands below from the repository root. Choose fresh outputs. The [reproduction guide](../docs/reproducibility.md) describes the tested environments. The [reporting manifest](manifest.json) ties all seven tables and eight figure pairs to their inputs and reporting source `e58dbb21c5d9603bcba1c03fd6c22b29e5a61936`. Use `make figures OUT=scratch/audit` to render a separate copy.

### 1. Bootstrap study and data

**Supported wording.** A fixed-split study of 569 WDBC cases and 30 features used 100 logistic bootstrap refits. Keep the counts exact.

- The [pilot archive](../results/pilot/run.json) gives 426 training and 143 evaluation cases, one reference and 100 refits. Class 1 is benign. Check `n_train`, `n_test`, `names`, `completed` and the 101 records. Only training rows were resampled. Scaling was refitted.
- [Configuration](../configs/pilot.yaml) · [Data split](../src/statxai/datasets.py) · [Fitting](../src/statxai/models.py) · [Bootstrap](../src/statxai/bootstrap.py) · [Study design](technical_report.md#71-biomedical-data-and-refitting) · [Importance figure](figures/importance.png)
- Run `make reproduce-pilot OUT=scratch/audit` for claims 1 and 2. The archive entered Git in `a26e14c`. The exact generating revision is unknown. This is one split with fixed evaluation cases and background.

### 2. Discrimination and shortlist recovery

| Pilot result | Archived value | CV precision |
| --- | ---: | ---: |
| Reference AUROC | 0.9976939203354298 | 0.998 |
| Mean refit AUROC | 0.9966750524109017 | 0.997 |
| Mean refit Spearman | 0.792111234705228 | 0.792 |
| Mean top-five Jaccard | 0.5177777777777777 | 0.518 |
| Exact top-five recovery | 7/100 | 7% |

- In the [same archive](../results/pilot/run.json), check `summary.auroc.mean`, `summary.shapley.jaccard_5.mean` and `summary.shapley.exact_5.matches`. Sum the exact-set indicators for records 1–100. Fit 0 supplies the comparator. Use the [pilot configuration](../configs/pilot.yaml), command and provenance in claim 1.
- [Attribution](../src/statxai/attribution.py) · [Metrics](../src/statxai/metrics.py) · [Feature table](tables/pilot.csv) · [Results](technical_report.md#81-identical-auroc-different-shortlists) · [Discrimination](figures/discrimination.png) · [Selection frequency](figures/frequency.png)
- AUROC measures pair ordering. The 7% describes recovery of an unordered set, with no assertion of clinical accuracy or population coverage.

### 3. Paired biomedical comparisons

**Exact counts.** Three models × three conditions × 20 paired refits = 180 refits. Applying three methods to each of the 9 reference fits and 180 refits gives (9 + 180) × 3 = 567 vectors containing 17,199 scores. Thirty extra fixed-fit controls contribute 900 scores and no new fitted models.

- [Manifest and file inventory](../results/biomedical/run.json) · [Design](../configs/biomedical.yaml) · [Conditions](../src/statxai/biomedical.py) · [Attribution](../src/statxai/attribution.py) · [Results](technical_report.md#82-model-and-method-comparisons) · [Table](tables/biomedical.csv) · [Controls](tables/fixed_fit.csv) · [Rank matrix](figures/rank_matrix.png)
- For [original logistic](../results/biomedical/original_logistic.json), [forest](../results/biomedical/original_forest.json) and [XGBoost](../results/biomedical/original_xgboost.json), mean Shapley top-five Jaccard was 0.4621031746031745, 0.8166666666666667 and 0.5601190476190475. Rounded values are 0.462, 0.817 and 0.560.
- Source `48cd6af84d6d2bb55e53ae7c049ad93e67782c0a`. Run `make reproduce-biomedical OUT=scratch/audit`. The first 20 pilot draws overlap this comparison. The model ordering is specific to this design.

### 4. Monte Carlo study

**Supported counts.** The [manifest](../results/simulation/run.json) records 24 settings × 100 independent datasets = 2,400 datasets. Ten refits per dataset yield 24,000 refits and 26,400 total fits. Use these counts without rounding.

- [Configuration](../configs/simulation_full.yaml) · [Generator](../src/statxai/generator.py) · [Runner](../src/statxai/simulation.py) · [Independent rows](../results/simulation/datasets.csv) · [Settings](../results/simulation/settings.csv) · [Results](technical_report.md#84-proxy-credit-training-size-and-an-omitted-interaction) · [Table](tables/simulation.csv) · [Proxy](figures/proxy.png) · [Sample size](figures/sample_size.png)
- At training size 200, correlation 0.9 and no interaction, mean reference proxy importance was 0.26310565604580183 (0.263 log-odds) and mean refit AUROC was 0.814085613330816 (0.814).
- Source `2ea53773619ca9498a7c18399e163604f1772345`. Run `make reproduce-simulation OUT=scratch/audit`. Count independent datasets for MCSE. The inner refits share observations and the generating family is deliberately limited.

### 5. Two Shapley games

For a fixed function returning its first coordinate, an unused second coordinate receives interventional magnitude 0 and conditional population magnitude $|\rho|/\sqrt{2\pi}$. At $\rho=0.9$ the [archive](../results/analytical/run.json) records 0.35994553229758686 versus theory 0.35904805236128945, with sample MCSE 0.0006081593598601735. Report 0.359946 versus 0.359048 (MCSE 0.000608). Seven settings × 200,000 pairs = 1,400,000 pairs.

- [Configuration](../configs/analytical.yaml) · [Implementation](../src/statxai/analytical.py) · [Derivation](../docs/analytical.md) · [Results](technical_report.md#85-conditional-credit-without-functional-use) · [Figure](figures/analytical.png)
- Source `4277c77ae25513d931a57deaba7319ccffe90012`. Run `make reproduce-analytical OUT=scratch/audit`. This example changes the estimand at a fixed function. No clinical interpretation or new algorithm follows.

### 6. Validation and computational scope

At [`84e9067`](https://github.com/allen6711/stat-xai/commit/84e9067ac1e9bbfd21d618e62e4cbca362df6db3), [standard CI](https://github.com/allen6711/stat-xai/actions/runs/49681125702) passed 3/3 jobs. Both software platforms passed 289 tests in each mode. The [local record](https://github.com/allen6711/stat-xai/pull/7) describes 219,378 exact matches. Hosted macOS had 213,655 exact and 5,723 tolerated fields with no rejected fields or changed rankings. The [Ubuntu strict diagnostic](https://github.com/allen6711/stat-xai/actions/runs/49681125826) failed with 188,810 exact, 30,568 rejected and nine changed rankings, with zero membership changes across 2,094 tested sets. Preserve exact counts and separate conclusions. A single matching percentage would mix unlike quantities.

- [Archive inventory](manifest.json) · [Experiment configurations](../configs) · [Standard CI](../.github/workflows/ci.yml) · [Diagnostic CI](../.github/workflows/cross-platform.yml) · [Comparator](../src/statxai/regression.py) · [Integrity checks](../src/statxai/integrity.py) · [Report](technical_report.md#111-cross-platform-observation)
- Run `make check test-strict verify-integrity build`, then `make verify-replay OUT=scratch/audit-strict`. For the hosted Mac policy use `make verify-replay OUT=scratch/audit-portable COMPARISON=portable`. Inspect `comparison.json`. The [runtime figure](figures/runtime.png) supports timing claims only. CI logs and comparison records establish the platform outcomes.
- Timing, rendering and software versions matter. The native cause of the tied forest split choices is unresolved. See [limitations](../docs/limitations.md).

## Project-level CV examples

- AI-assisted StatXAI study of feature attribution across 100 logistic refits on 569 WDBC cases. Mean held-out AUROC was 0.997, mean top-five Jaccard was 0.518 and 7 of 100 refits recovered the original set.
- Paired comparison of three models and three attribution methods across 180 biomedical refits, with a separate 24-setting Gaussian simulation of 2,400 independent datasets and 24,000 logistic refits.
- Analytical comparison of two Shapley games for an unused correlated feature, with numerical checks on 1.4 million Gaussian pairs.
