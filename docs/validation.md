# Statistical and numerical validation

Stage 8 reviewed all 15 existing source modules, the original test suite and
all six configurations. The baseline was the clean merge `4845dd7` of PR #5,
with the same tree as `54cb25b`. The complete replay used clean `2691ebf`.
No scientific field changed.

## Run from the repository root

Use the locked Python 3.12 environment, Git history for source verification
and a local filesystem supporting hard links. Choose a **new** scratch path.

```sh
uv pip check
uv run ruff check .
uv run ruff format --check .
uv run pytest
uv run pytest -W error
git diff --check
uv run python -m statxai.regression scratch/full-validation
```

The [replay command](../src/statxai/regression.py) runs the pilot, biomedical,
full simulation and analytical CLIs, then renders the checked-in and fresh
inputs separately. It writes `results/`, `archive-reports/`, `fresh-reports/`
and `comparison.json` under the new path. The initial directory must be
absent, outside `results/` and `reports/`. No prior tasks are reused.
Structural or integrity failures stop validation. Scientific differences
produce a nonzero exit and identify the experiment, record, field,
expected and observed values, absolute error and relative error when
defined. Ordinary pytest uses small cases, including deliberate mutations.

The tested Mac ran macOS 15.0 arm64, Python 3.12.4, uv 0.11.32, NumPy 2.2.4,
SciPy 1.16.2, pandas 2.2.3, scikit-learn 1.7.2, SHAP 0.49.1, XGBoost 3.0.5,
Matplotlib 3.10.6, pytest 8.4.2 and Ruff 0.13.2. A direct XGBoost import
failed to locate `libomp.dylib` on this machine. On macOS the command
defaults the child processes' OpenMP fallback to scikit-learn's bundled
library when present. See the [standalone commands](../README.md#run-the-paired-check-and-biomedical-experiment)
for XGBoost. A different wheel, BLAS or renderer can affect reproducibility.

| Check | Before changes | After changes |
| --- | ---: | ---: |
| pytest | 261 passed in 29.90 s | 279 passed in 30.79 s |
| pytest with warnings as errors | 261 passed in 28.49 s | 279 passed in 32.13 s |
| Ruff format | 28 files | 31 files |

Both runs passed dependency checks (32 packages), lint, formatting and
`git diff --check`. No failures, skips, deselections or warnings occurred.
Coverage tooling was unavailable. Dependencies stayed fixed.

## Replay results

| Run | Verified comparisons | Elapsed seconds |
| --- | --- | ---: |
| Pilot | 1 reference, 100 refits and 3,030 scores | 0.334 |
| Biomedical | 9 references, 180 refits, 567 vectors with 17,199 scores and 30 controls with 900 scores | 51.279 |
| Simulation | 24 settings × 100 datasets, 24,000 refits, 26,400 total fits, 4 workers, 0 cached | 28.912 |
| Analytical | 7 settings × 200,000 pairs, 35 primary fields and all diagnostics | 0.212 |
| Reporting from archives | 8,793 scientific values and all 23 files byte-identical | 1.556 |
| Reporting from fresh runs | 8,793 scientific values identical, 54 timings changed | 1.629 |

The command took 91.00 s including startup and comparison. Times in the
table come from the individual manifests. The three-refit methods check
and the 16-dataset simulation smoke configuration also completed separately.
For all three models the paired check reproduced the original-condition
reference and first three refits, including scores and agreement metrics.

The comparator requires exact scientific equality, including row keys,
order, configuration, fixed backgrounds, sampled IDs, coefficients,
prediction and ranking metrics, diagnostics, feature summaries, selection
frequencies, correlation pairs and method comparisons. CSVs use round-trip
parsing. The [seven table schemas](results.md#tables) include two intentional
12-column tables and a labeled 9 × 9 matrix. The established difference of
at most 9.87 × 10⁻¹⁷ against the external simulation table concerns CSV
parsing. Both replays here used the local archive as the baseline.

Execution fields are `started_at_utc`, `python`, `platform`, `packages`,
`git_commit`, `git_dirty` and `source_sha256`. Timings include `seconds`,
`fit_predict_seconds`, `dataset_seconds` and simulation summaries of seconds.
Source hashes, file checksums, simulation signatures and cache use are
checked separately. Timestamps and runtime measurements need not repeat.
Only `biomedical.csv` and the PNG and SVG of the runtime plot differed
with fresh timings. The renderer converts seconds to milliseconds. Image
hash differences are reported separately from scientific differences.
Before rendering, the existing archive reader checks recalculated summaries
with absolute tolerance 10⁻¹⁴ and relative tolerance 10⁻¹² for floating-point
reductions. The analytical theory check uses relative tolerance 10⁻¹⁴
with zero absolute tolerance. The replay still compares stored values exactly.

## Independent statistical checks

- **Sampling.** Reconstructed the 569 × 30 WDBC split with stratified
  shuffle splits. Malignant and benign counts were 159/267 in training,
  53/90 in evaluation and 75/125 in the reduced training set. Class 1 is
  benign. Recreated all 280 bootstrap index sequences by sampling training
  IDs with replacement and checked the 16 donor IDs per biomedical run.
  Models within a condition shared draws and fixed evaluation cases. The
  reduced sample supplied its own background. The injected column used
  training moments and seed 303 in training then evaluation order. The
  original, reduced and injected training sets had 29, 36 and 35 pairs
  with |r| ≥ 0.85.
- **Predictions and attribution.** Each logistic fit rescales its own
  training sample. Reconstructed all 164 logistic fits from the intercept
  and slopes in original units. Independent rank-sum AUROC, log loss and
  mean absolute contributions differed by at most 1.12 × 10⁻¹⁶,
  1.81 × 10⁻¹⁶ and 1.12 × 10⁻¹⁵ respectively from floating-point order.
  The baseline at the fixed training mean matched exactly. Maximum local
  errors were about 2.13 × 10⁻¹⁴ for log-odds, 1.55 × 10⁻⁸ for forest
  class-1 probability and 2.39 × 10⁻⁶ for XGBoost margin. Existing absolute
  limits of 10⁻¹⁰, 10⁻⁶ and 10⁻⁵ account for double precision, tree
  representation and accumulated margin rounding, respectively.
- **Forest boundary.** For refit 3, evaluation index 66, unadjusted SHAP
  summed to 0.040365 against 0.024740. The existing correction to upward
  float32 rounding in SHAP's private copy reduced the error to 8.14 × 10⁻⁹.
  Fitted thresholds and probabilities were identical before and after.
- **Loss methods.** Permutation averages signed loss increases from
  independent column shuffles. Marginal SAGE supplies missing columns
  jointly from each donor, averages probabilities before log loss and
  allocates risk decreases along random orders. Both clip valid endpoint
  probabilities at 10⁻¹⁵ and 1 − 10⁻¹⁵. Prediction scoring retains
  scikit-learn's dtype-dependent clipping. For the [nonlinear example](../tests/test_loss_methods.py),
  risks for ∅, {1}, {2} and {1,2} were 0.740303, 0.882099, 0.388264 and
  0.488423. Averaging both orders gave (−0.120977, 0.372857). At 50,000
  orders per case with seed 901, the estimate (−0.120915, 0.372795)
  differed by 0.40 MCSE per feature. Efficiency error was 9.10 × 10⁻¹⁴,
  and the maximum archived biomedical efficiency error was 6.66 × 10⁻¹⁶.
  Both meet the unchanged 10⁻¹⁰ summation tolerance. Dummy-feature checks
  passed. These loss scores and mean absolute Shapley values target
  different quantities. SAGE here uses marginal replacement throughout.
- **Rankings.** Average ranks handle Spearman ties, Kendall uses tau-b,
  and stable feature order breaks tied top-k cutoffs. Constant-vector
  correlations are null and omitted from their summary denominators.
  With overlap m, Jaccard is m/(2k − m). Pilot refits 9 and 19 both had
  AUROC 0.996226 and top-five Jaccard 1 and 1/9 respectively. Across
  refits, mean AUROC was 0.996675 (reference 0.997694), mean Spearman
  0.792111, mean top-five Jaccard 0.517778 and exact recovery 7/100.
  Selection rates, sample SDs and linearly interpolated quantiles exclude
  fit zero and fixed-fit seed controls.
- **Simulation.** Verified the [generator](simulation.md) with three
  independent Gaussian signals, one correlated proxy and eight independent
  noise columns. Only the signals enter the logit with coefficients
  (1.4, −1, 0.75), intercept −0.2 and optional interaction 1.2 X₁X₂.
  Main-effects fits omit that interaction. The grid varies size, correlation
  then interaction. `SeedSequence([40319, setting, repeat]).spawn(2)`
  separates the data stream from the uint64 bootstrap seed. Each task
  draws training rows followed by 500 independent evaluation rows.
  All 38,400 dataset metrics and 1,536 setting values matched exactly.
  Recomputing 16 measures per setting with Python's `statistics` module
  gave maximum absolute differences of 3.33 × 10⁻¹⁶ for means,
  5.55 × 10⁻¹⁷ for sample SDs and 6.94 × 10⁻¹⁸ for MCSEs. All nonmissing
  counts matched. Only this independent reduction allows 10⁻¹⁴ absolute
  error for differences in summation order. MCSE uses the sample SD
  across independent datasets divided by the square root of their count.
  Plotted simulation bars extend two MCSEs in each direction.
- **Analytical benchmark.** Enumerated all four coalitions and both
  orders for each [game](analytical.md), including singular endpoints
  on their support. Allocations (X₁, 0) and (X₁ − ρX₂/2, ρX₂/2) both
  reconstruct X₁. The conditional magnitudes are
  √(2/π)√(1 − 3ρ²/4) and |ρ|/√(2π). Reconstructed the same streams and
  checked sample and population MCSEs. At zero correlation the X₂
  estimate and both MCSEs vanish, with a null standardized discrepancy.
  The conditional X₁ result at ρ = −0.9 remains 3.290 population MCSEs
  above theory. The maximum conditional efficiency error was 4.44 × 10⁻¹⁶.

These checks condition on the evaluation cases and backgrounds. The
fixed-fit seed controls isolate attribution sampling from retraining.
Neither evaluation nor background sampling uncertainty is estimated.
Bootstrap percentiles describe the observed refits without establishing
confidence coverage, clinical utility or causality.

## Reproduced defects and safeguards

All malformed inputs and publication failures were exercised in temporary
directories. No invalid case below was found in the checked-in results.

| Finding | Reproduction and correction |
| --- | --- |
| Input correctness | A label column broadcast two losses into four, a single coefficient explained two features, and short names dropped scores. Shape and finite-value checks now enforce alignment before calculation. |
| Model and ranking validation | Overlapping IDs, NaN forest input, labels 1/2, a malformed prediction of 1.2 and boolean k were accepted. Guard disjoint IDs, class labels, output shape, probability range and integral cutoffs. Infinite probabilities now fail before clipping. |
| Configuration and provenance | A second YAML refit count silently replaced the first. Reject duplicate mapping keys. New pilot and methods runs record Git revision and dirty status. |
| Reporting integrity | In-range but incorrect draws, wrong donor IDs, an exact-match count of 999 and a feature-level model override went undetected. Reconstruct IDs, check counts and columns, and retain run identifiers. Lazy loading of prediction metrics keeps scikit-learn out of rendering. |
| Checkpoint recovery | A JSON-only scan missed unrelated files. Reject unexpected entries and symlinks while ignoring unpublished regular `.tmp` files. Validate task identity, signature, checksum, schema and finite ranges before reuse. |
| Publication | A linked output directory redirected writes. Reject linked destinations before resolution. A list-valued manifest raised a type error. Validate hash mappings before replacement. The hard-stop case below motivated a complete backup before changing any managed report. |

In a six-task test, a controlled interruption before task three left two
verified checkpoints. Resuming reused both and computed only the four
missing tasks, matching uninterrupted execution. Serial and parallel
checks agreed. Task keys determine seeds independently of execution order.
Workers limit numerical libraries to one thread. A real single-class fit
in a two-row worker test failed with task and replicate IDs and published
no archive. Concurrent JSON attempts yielded one complete file.

## Report recovery

The old replacement sequence moved files into temporary storage before
installation. A controlled child exit after one installation left an
incomplete destination without its manifest. The new writer reserves
`.statxai-publish/` inside the output, hard-links the prior generation
there, replaces individual files and publishes the manifest last. A
simulated permission failure rolled back while a second publisher was
blocked. A child exiting with status 73 after the first replacement left
all 23 prior outputs and their manifest intact in the recovery directory.

1. Stop writers and preserve the affected directory, including hidden files.
2. Check the destination and the recovery directory separately. Validate
   each candidate's manifest against all 23 `output_sha256` entries. A
   stop during backup can leave the original destination complete.
3. Copy a verified generation to a fresh location and recheck its hashes.
   If neither is complete, recover from verified Git files or run
   `uv run python -m statxai.visualization --output scratch/report-recovery`
   against verified archives. Preserve unrelated files separately.

Recovery is manual. Per-file replacement and a completion manifest do
not guarantee a consistent snapshot to concurrent readers, protection
from uncooperative writers or durability through power loss.

## Integrity and provenance

The before and after SHA-256 inventories matched for all 50 files
(18 archives, 7 tables, 16 figures, the report manifest, 6 configurations,
`pyproject.toml` and `uv.lock`). To calculate the same ordered inventory,
run the following before and after validation and compare the outputs.

```sh
git ls-files results reports configs pyproject.toml uv.lock | grep -v gitkeep | xargs shasum -a 256
```

The [historical reporting manifest](../reports/manifest.json) verified
18 inputs and 23 outputs. Source hashes were checked against the recorded
Git blobs, including consistency of the nine biomedical model files.

| Source | Recorded revision | Verified |
| --- | --- | ---: |
| Biomedical | `48cd6af84d6d2bb55e53ae7c049ad93e67782c0a` | 10/10 |
| Simulation | `2ea53773619ca9498a7c18399e163604f1772345` | 12/12 |
| Analytical | `4277c77ae25513d931a57deaba7319ccffe90012` | 13/13 |
| Reporting | `e58dbb21c5d9603bcba1c03fd6c22b29e5a61936` | 6/6 |

The original pilot recorded eight hashes without a commit ID. Only four
match the first Git commit `a26e14c`. The differences concern
`bootstrap.py`, `cli.py`, `io.py` and `models.py`. The exact historical
source tree cannot be certified from that evidence. Its archived scientific
values reproduced exactly.
