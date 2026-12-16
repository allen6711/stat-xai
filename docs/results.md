# Reproducing the tables and figures

From the repository root, use the locked Python 3.12 environment. To compare
a fresh build with the checked-in files, choose an unused directory.

```sh
uv run python -m statxai.visualization --results results --output scratch/report-check
```

The default command `uv run python -m statxai.visualization` reads `results/`
and publishes to `reports/` when the destination is fresh. Existing tables,
figures or a manifest block publication. For deliberate regeneration in
place, run `uv run python -m statxai.visualization --replace`. Replacement
requires the prior manifest and matching checksums for all 23 managed
outputs. Save edited files separately and use a fresh destination if a
checksum differs. Input and output directories must be separate.
After an interrupted replacement, follow the [recovery procedure](validation.md#report-recovery).

## Inputs and provenance

Every table and figure comes from the local experiment archives. Reporting
reconstructs the seeded bootstrap and donor indices to check the archived
draws. It validates summaries without fitting models or importing
scikit-learn, SHAP or XGBoost.

- [Pilot](../results/pilot/run.json) contains a reference fit and 100 refits.
- The [biomedical manifest](../results/biomedical/run.json) lists nine
  condition–model archives and three training correlation files. The 189
  fits produced 567 attribution vectors. The 30 seed controls reuse fitted models.
- The [simulation manifest](../results/simulation/run.json) records checksums for
  `datasets.csv` and `settings.csv`. The 2,400 datasets contain 24,000 refits.
- The [analytical archive](../results/analytical/run.json) covers seven
  correlations with 200,000 Gaussian pairs per setting.

The renderer checks CSV round trips, 300 DPI PNGs, vector SVGs and unchanged
input hashes in a staging directory. It installs the [reporting manifest](../reports/manifest.json)
last. SHA-256 paths are relative to the input directory, `src/statxai/` and
the output directory respectively. The manifest records the source revision,
environment and elapsed seconds through validation and hashing. Timestamps
and timings vary. Rendering libraries can also change image bytes across systems.

## Tables

| Table | Rows × columns | Unit of analysis and fields |
| --- | --- | --- |
| [Pilot](../reports/tables/pilot.csv) | 30 × 11 | One Shapley feature per row in descending reference order |
| [Biomedical](../reports/tables/biomedical.csv) | 27 × 18 | Condition, model and method with training size, refit count, prediction, agreement and time summaries |
| [Features](../reports/tables/features.csv) | 819 × 13 | Pilot fields plus model and condition, including the injected proxy and signed permutation and marginal SAGE scores |
| [Fixed fit](../reports/tables/fixed_fit.csv) | 30 × 12 | Original condition, model, method and seed 902–906 with eight agreement metrics against seed 901 |
| [Method pairs](../reports/tables/method_pairs.csv) | 27 × 12 | Condition, model and two methods with eight agreement metrics on their reference fit |
| [Rank correlations](../reports/tables/rank_correlations.csv) | 9 × 9 | Labeled Spearman matrix across the original 30 features |
| [Simulation](../reports/tables/simulation.csv) | 24 × 14 | Training size, correlation, interaction, completed datasets and five means with MCSEs |

Feature rows retain the reference score and the refit count, mean, sample SD,
empirical quantiles and top-3, top-5 and top-10 selection proportions.
Refit summaries exclude replicate zero. Agreement uses Spearman correlation,
Kendall tau-b, Jaccard similarity and exact set agreement at each cutoff.
The biomedical table averages exact-match indicators over refits. Fixed-fit
and method-pair rows retain individual indicators. Both tables use the
12-column schemas described above and defined in the
[reporting implementation](../src/statxai/report_data.py).

## Reading the figures

- [Discrimination](../reports/figures/discrimination.svg) plots the 100 pilot
  refits at their observed AUROC and Spearman coordinates. Color gives
  top-five Jaccard. Refits 9 and 19 span the widest Jaccard range at a tied
  AUROC. They shared five and one features with the reference top five.
- [Importance](../reports/figures/importance.svg) shows the 12 leading
  reference features. The 2.5th–97.5th percentiles describe variation
  across refits without asserting population coverage.
  [Frequency](../reports/figures/frequency.svg) ranks features by top-five
  inclusion. Ties retain reference order, with original feature order
  breaking reference ties.
- [Rank matrix](../reports/figures/rank_matrix.svg) compares original
  reference rankings on the same 143 cases using average ranks for ties.
  Agreement concerns ordering. Attribution scales and estimands differ.
- [Proxy attribution](../reports/figures/proxy.svg) uses reference-model
  scores. [Sample size](../reports/figures/sample_size.svg) uses the mean
  refit-to-reference Spearman correlation within each dataset. Both show
  the observed means and ±2 MCSE across 100 independent datasets per setting.
  MCSE is the sample SD of dataset-level estimates divided by √100.
  The bars describe Monte Carlo uncertainty in each simulation mean.
- [Analytical benchmark](../reports/figures/analytical.svg) compares the
  conditional estimate with |ρ|/√(2π) and the interventional zero for X₂
  when the prediction equals X₁.
- [Runtime](../reports/figures/runtime.svg) plots mean attribution wall time
  per original-condition refit in milliseconds on a log axis. Multiply
  `seconds` by 1,000. The separate `fit_predict_seconds` covers fitting and
  prediction. Measurements used macOS 15.0 arm64, Python 3.12.4, one thread,
  scikit-learn 1.7.2, SHAP 0.49.1 and XGBoost 3.0.5. These timings are
  descriptive and cannot establish speedups across environments.

## Numerical verification

During development, keyed comparisons with the earlier StatXAI baseline
matched all row keys and column names. The baseline is identified in the
[provenance statement](../reports/technical_report.md#112-provenance-and-assistance). Of 8,793 non-key scientific values,
8,629 matched exactly. The 164 differences in the simulation table were
at most 9.87 × 10⁻¹⁷. Reading the local settings with the earlier renderer's
default Pandas parser reproduced that table exactly. This pipeline retains
the source floats with `float_precision="round_trip"`. The comparison
excluded the 54 execution-dependent timing fields. The subsequent
[local strict replay](validation.md) matched all 8,793 scientific values
in each reporting path against the current archives.

## Rendering checks

Matplotlib initially embedded raster colorbars in SVG. The exporter keeps
the colorbars and heatmap cells as vector paths. On macOS, AppKit enlarged
translated glyphs when reading the original SVG. Applying the translation
to a surrounding group preserved the glyph scale. All eight SVGs were
rendered again in AppKit and checked alongside the PNGs. Close estimates
can still overlap at their actual simulation coordinates.
