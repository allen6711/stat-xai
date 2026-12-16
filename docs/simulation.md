# Gaussian simulation

## Outcome and fitted model

The [full configuration](../configs/simulation_full.yaml) varies training
size (200, 500, 1,000), correlation ρ (0, 0.3, 0.6, 0.9) and an interaction
switch I (off, on), in that order. Each setting has 100 independent
training and evaluation pairs. The [smoke run](../configs/simulation_smoke.yaml)
uses the extreme sizes and correlations with two repetitions per setting.

For each pair, draw a single (n + 500) × 12 array of independent standard
normals. The first three columns are signals. Replace column four, ε, by
the proxy ρX₁ + √(1 − ρ²)ε. Columns five through twelve remain independent
noise. Draw binary outcomes with positive-class probability expit(η), where

    η = −0.2 + 1.4 X₁ − X₂ + 0.75 X₃ + I × 1.2 X₁ X₂.

Use the first n rows for training and the remaining 500 for evaluation.
The logistic pipeline estimates a new scaler and an L2 fit (C = 1) on all
12 main effects at every fit. When I = 0 the model family contains the
generating mechanism, although regularization affects the estimate. When
I = 1 the fitted model omits the product term.

## Nested variation

Fit the reference on the entire training sample. Draw ten ordinary bootstrap
samples of size n with replacement. Hold the evaluation rows and original
training means fixed. Use the mean absolute [linear Shapley contribution](attribution.md)
in positive-class log-odds. Each refit ranking is compared with its own
dataset's reference ranking.

- **Within one dataset**, `auroc` and `auroc_sd` summarize the ten refits.
  The reference supplies `reference_auroc`, `signal` (X₁), `proxy` and `noise`
  (mean over eight noise coordinates). The `_refit` columns average proxy
  or noise scores across refits. Exact agreement is the fraction of refits
  recovering the reference set.
- **Across datasets**, each row contributes once. For each metric,
  `_sd_across` uses the sample SD of its nonmissing dataset values. Its
  Monte Carlo standard error is that SD divided by √`_count`. Undefined
  rank correlations are omitted. The ten dependent refits within a row
  contribute no extra independent replicates.

For example, at n = 200, ρ = 0.9 and I = 0, the mean within-dataset AUROC
SD was 0.01446. The SD of dataset mean AUROCs was 0.02282. With 100 datasets
the MCSE of the setting mean was 0.00228. MCSE measures precision of the
simulation average. It gives no uncertainty interval for a single fit.

## Reproduction and recovery

The [runner](../src/statxai/simulation.py) spawns two NumPy SeedSequence
children from the master seed (40319 full, 90319 smoke), zero-based setting
and zero-based repeat. The first drives [generation](../src/statxai/generator.py).
One unsigned 64-bit state value from the second seeds the bootstrap.
Four processes run the full study with one numerical thread each. The smoke
run is serial. Output order follows the design even when jobs finish out of order.

Start with `make reproduce-simulation OUT=scratch/reproduction` in a fresh
destination. To [resume an interrupted simulation](reproducibility.md) at
the same revision, use the CLI with the original configuration and path,
for example `uv run python -m statxai.cli simulation configs/simulation_full.yaml scratch/reproduction/simulation`.
The sibling directory `.statxai-checkpoints/<output-name>/<signature>/`
holds one local JSON file per dataset. The signature includes configuration,
Python, platform, package versions, source hashes and Git revision. Each
checkpoint's signature, checksum, fields and task identity are checked.
An incompatible or corrupt file stops the run. Move that file aside to
regenerate its task. A change to the signature starts a separate cache.

Both CSVs are read back at round-trip precision before the archive is
published. The [manifest](../results/simulation/run.json) records file hashes,
elapsed wall time and summed dataset runtimes, including any reused tasks.
Completed archives cannot be overwritten.

## Observations

At n = 200 without interaction, the mean reference proxy score fell from
0.1286 at ρ = 0 to 0.1098 at 0.3, then rose to 0.2631 at 0.9. The endpoint
difference was 0.1345 (MCSE 0.0216 from independent settings). The corresponding
mean refit AUROC difference was −0.00038 (MCSE 0.00303).

Mean proxy and per-noise-feature scores fell with increasing n in every
correlation and interaction combination. At ρ = 0.9 without interaction,
the proxy mean reached 0.1227 by n = 1,000. The exact top-three recovery
rate rose from 67.3% to 99.4%, while top-five recovery rose from 17.9% to
20.6%. Small scores can still compete closely for rank.

The interaction settings had lower mean refit AUROC and lower mean X₁
attribution in all 12 comparisons at the same n and ρ. Ranking changes varied
in direction. Changing the outcome equation also changes the prediction
problem, so these comparisons cannot isolate the cost of omitting the product
term. The findings concern this Gaussian design and fitted-model attribution.
They establish neither causal effects nor clinical relevance.

The design and sampling conventions reproduce the earlier StatXAI study.
See the [provenance statement](../reports/technical_report.md#112-provenance-and-assistance)
and the current [simulation configuration](../configs/simulation_full.yaml).
