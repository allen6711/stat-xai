# Reproducing StatXAI

Use Git with full history, GNU Make, uv and Python ≥3.12,<3.13. Tests used
CPython 3.12.4 and uv 0.11.32. Keep [uv.lock](../uv.lock) and the
[package requirements](../pyproject.toml) together. Other Python patch
versions and platforms have no validation claim here.

```sh
git clone https://github.com/allen6711/stat-xai.git
cd stat-xai
export UV_PYTHON=3.12.4
make install
make check
make verify-integrity
make verify-replay OUT=scratch/full-reproduction
```

Check out the desired commit before installing. Installation runs
`uv sync --locked`. Git, interpreter, package and isolated build-backend
downloads may need network access. Once installed, studies use bundled or
generated data and can run with `UV_OFFLINE=1` in the unchanged environment.

## Commands and outputs

| Make target | Purpose |
| --- | --- |
| `help`, `install` | List targets or sync the locked environment |
| `check` | Run `lint`, `format-check`, `test` and `uv pip check` |
| `test-strict` | Repeat pytest with warnings as errors |
| `build` | Build the sdist and wheel in ignored `dist/` with uv and Hatchling |
| `verify-integrity` | Check archives, tables, figures and Git provenance without fitting |
| `smoke` | Run 5 pilot refits, 3 per methods model, 2 per biomedical run, 16 synthetic datasets, the analytical grid and headless rendering |
| `reproduce-pilot`, `reproduce-methods` | Run the 100-refit pilot or three-model integration check |
| `reproduce-biomedical`, `reproduce-simulation`, `reproduce-analytical` | Run the corresponding full configurations |
| `figures` | Render seven tables and eight PNG/SVG pairs from checked-in inputs |
| `verify-replay` | Run four full studies and render both historical and fresh inputs |

Individual targets create a new named child of `OUT` (default
`scratch/reproduction`). For example, `make reproduce-pilot OUT=scratch/second`
writes `scratch/second/pilot/run.json`. The replay uses `OUT` itself, default
`scratch/full-reproduction`. Choose fresh destinations. Targets refuse
existing destinations and resolved paths inside `results/` or `reports/`.
The replay command is `uv run python -m statxai.regression <new-directory>`.

Make limits OpenBLAS, OpenMP, MKL, Accelerate and NumExpr to one thread
each. The full simulation retains four processes with internal threadpool
limits. Rendering uses Agg and an ignored project-local Matplotlib cache.

**OpenMP.** The [launcher](../src/statxai/runtime.py) tests XGBoost in a
child process with the inherited environment first. On macOS, if that
fails, it probes scikit-learn's bundled library, an active Conda prefix
and Homebrew's `libomp` prefix when available. The working fallback precedes
the existing `DYLD_FALLBACK_LIBRARY_PATH` in the child. Direct CLI users
can set that variable to a compatible library directory before starting
Python. The bundled library worked locally and on hosted macOS. Homebrew
libomp was absent locally. The Ubuntu runner had `libgomp1` and loaded the
wheels' GNU OpenMP libraries. Check the runtime and the original loader
error if imports fail. No system package is installed by Make.

**Recovery.** For an interrupted individual simulation with no published
archive, rerun the CLI with the same configuration and destination,
for example `uv run python -m statxai.cli simulation configs/simulation_full.yaml scratch/reproduction/simulation`.
The [protocol](simulation.md) describes task IDs and signatures. Valid
checkpoints are reused under the same implementation and environment.
A two-worker check reused the first row with reversed JSON key order,
computed the other five and preserved both CSV schemas and scientific
values. Full regression always starts fresh and requires zero cache hits.

## Distribution check

Use a separate environment and explicit paths. From the project root after
`make build`, the following installs locked runtime dependencies and the
wheel without the editable project.

```sh
UV_PROJECT_ENVIRONMENT=.cache/wheel-env uv sync --locked --no-dev --no-install-project
PY="$PWD/.cache/wheel-env/bin/python"
uv pip install --python "$PY" --no-deps dist/statxai-0.1.0-py3-none-any.whl
uv pip check --python "$PY"
"$PY" -I -m statxai.cli --help
"$PY" -I -m statxai.visualization --help
"$PY" -I -m statxai.cli pilot "$PWD/configs/pilot.yaml" "$PWD/scratch/wheel-pilot" --refits 5
```

At `4f632d7`, a separate clean clone installed 32 packages. Its builds
matched the development builds byte for byte. Both contained all 19
modules, with no cache, scratch, environment or credential files. The
sdist included tracked research files. The wheel contained the package
and distribution metadata. A separate 27-package wheel environment ran
both help commands, all three methods models and headless reporting from
outside the checkout. Results matched the checkout and all 23 report
files matched byte for byte.

## Validation and release criteria

Release validation requires a strict local reference replay and all three
jobs in the [standard workflow](../.github/workflows/ci.yml). The separate
[Ubuntu diagnostic](../.github/workflows/cross-platform.yml) measures
cross-platform sensitivity. GitHub branch rules are managed separately.

| Objective | Required evidence |
| --- | --- |
| Software portability | Both Ubuntu 24.04 x86_64 and macOS 15 arm64 must install locked dependencies, pass compatibility checks, Ruff and both pytest modes, build the package and complete smoke experiments with headless reporting. |
| Reference reproduction | Run strict replay locally on the reference Mac (tested on macOS 15.0 arm64). Standard CI requires a full hosted macOS replay with the explicit portable policy below. Any rejected difference or changed ranking fails the replay. |
| Cross-platform sensitivity | A separate Ubuntu job repeats the full study in strict mode. A mismatch fails that job and requires investigation. Standard validation can pass while this diagnostic fails. |

Both workflows run on pull requests to `main`, pushes to `main` and manual
dispatch. The [shared job](../.github/workflows/check.yml) checks archive
integrity and Git history on every runner. Each replay starts from a new
directory and rejects cached simulation tasks. Bash propagates failures
through `tee`. Preservation checks and artifact upload run even after failure.
The archived files remain the common comparison baseline. Replacing them
with runner output would obscure changes in the fitted models.

Open [standard validation](https://github.com/allen6711/stat-xai/actions/workflows/ci.yml)
or [cross-platform sensitivity](https://github.com/allen6711/stat-xai/actions/workflows/cross-platform.yml),
select a run and download its artifact within 14 days. The software
artifacts contain test XML. The `portable-macos-15` and `strict-ubuntu-24.04`
artifacts include `replay/comparison.json` after comparison. Check
`evidence/environment.log` for the tested revision (often the PR test merge),
platform, Python and packages. The comparison records the checkout's dirty
state. The Ubuntu artifact also includes `evidence/forest.json` for the
flagged fits. If execution stops before comparison, inspect the step logs.

Integrity checks cover 18 inputs, 23 outputs, the simulation's CSV hashes,
table values and schemas, 300 DPI PNGs, vector SVGs and internal references.
Historical source checks require the Git objects listed in the
[validation guide](validation.md#integrity-and-provenance). A shallow
clone or unpacked distribution may lack them. The pilot has eight source
hashes and no recorded commit. Its exact historical source remains unknown.

### Strict comparison policy

Scientific fields must match exactly, including signed scores, rankings,
sample identifiers, draws, counts and configuration. The independent
reduction check alone allows 10⁻¹⁴ absolute error for different summation
orders. Execution timings, platform metadata, provenance and image bytes
are examined separately. The [comparator](../src/statxai/regression.py)
writes `comparison.json` with expected and observed values, absolute differences and relative
differences when defined. Strict comparison is the default. Any change in feature order,
ties or top-k membership fails either mode, even within score tolerances.

To repeat the Ubuntu check in a full checkout, run
`make verify-replay OUT=scratch/strict-replay`. Make sets the thread limits
above and invokes the same strict comparator as
`uv run python -m statxai.regression scratch/strict-replay`. Use a fresh
path for each invocation. A nonzero exit after comparison leaves the
discrepancy records available for inspection.

The hosted Mac uses portable mode based on the initial strict runs.
To opt in locally, run
`make verify-replay OUT=scratch/portable COMPARISON=portable` or
`uv run python -m statxai.regression scratch/portable --comparison portable`.
Each mode counts exact JSON leaves (including identifiers) and non-key
scientific CSV cells separately. The report lists tolerated values,
unresolved discrepancies, ranking changes and maximum errors.

Portable allowances require finite values on both sides and are confined
to these biomedical fields. A tolerated score change still fails the run
if it creates or breaks a tie, even when the top-k sets are unchanged.

| Field | Absolute limit |
| --- | ---: |
| Training pair correlations, logistic log loss and SAGE risks | 10⁻¹⁴ |
| Logistic original-scale coefficients and intercept | 5 × 10⁻¹² × max(1, absolute archived value) |
| Logistic scores, feature summaries, baseline and residuals | 10⁻¹² |

The same limits apply to corresponding fresh report fields. Near-unit
correlations and average losses are reductions in double precision.
Raw coefficients scale inversely with feature units. Applying the observed
coefficient changes to the 143 evaluation rows shifted logistic logits by
at most 8.95 × 10⁻¹³ on hosted macOS and 1.31 × 10⁻¹² on Linux. On the
training SD scale, slope changes were below 3 × 10⁻¹³ on both. The limits
allow small variations in solver arithmetic and keep the score bound two
orders below the existing 10⁻¹⁰ reconstruction threshold. These are
implementation checks without a statistical coverage interpretation.
All other fields retain strict comparison, including tree outputs, AUROC,
seeds, sampling, rank statistics, frequencies, grids and counts.

Use `uv run python scripts/diagnose_forest.py path/to/comparison.json` on
each platform to inspect affected forests. It refits the flagged archived
draws and emits input hashes, predictions, seeds, split features, thresholds
and node weights. Use the same Ubuntu comparison file on both machines
to select the same fits. Diagnostics preserve the replay's exit status.

### Stage 9 comparison and forest diagnostics

The [second hosted run](https://github.com/allen6711/stat-xai/actions/runs/49676407571)
tested the PR merge for `9a0ebc6`. Both software jobs passed 287 tests
in each mode. The two hosted runs described here preceded the workflow
split. They used CPython 3.12.4 and uv 0.11.32.

| Replay at this revision | Exact | Within tolerance | Rejected | Changed rankings |
| --- | ---: | ---: | ---: | ---: |
| Local macOS 15.0 arm64, strict | 219,378 | 0 | 0 | 0 |
| Hosted macOS 15.8.3 arm64, portable | 213,655 | 5,723 | 0 | 0 |
| Ubuntu 24.04 x86_64, strict | 188,810 | 0 | 30,568 | 9 |

Counts cover 161,856 JSON leaves including identifiers and 57,522
scientific CSV cells. They mix scores, protocol fields and derived
summaries, so the fraction matching has no overall statistical meaning.
All 5,723 tolerated Mac differences matched the first strict run field
for field. Ubuntu completed all experiments with zero cached tasks.
The number of differences varied between runners. The nine changed
rankings and all 2,094 unchanged top-k sets persisted.

For the four affected forests, the hashes of float32 predictors and
labels matched across diagnostic refits, as did all 256 tree seeds.
One of the 64 trees per fit chose a different split. The table shows
the first differing node using zero-based indices. For each candidate,
sum 2ab/(a+b) over both children, with a and b the bootstrap-weighted
class counts. Exact fractions show the same weighted Gini sum for the
two partitions at each node.

| Condition / fit | Tree / node | Local Mac | Ubuntu | Both sums |
| --- | --- | --- | --- | ---: |
| Original / reference 0 | 53 / 8 | mean area | worst texture | 692/105 |
| Original / refit 6 | 54 / 5 | mean concave points | worst perimeter | 944/175 |
| Injected / refit 11 | 16 / 2 | radius error | worst fractal dimension | 2884/867 |
| Injected / refit 18 | 8 / 5 | smoothness error | worst radius | 373/38 |

The reason for the different choices between tied candidates remains
unresolved. This observation arose during validation, outside the primary
study design. It applies to these data, fits and environments. The pilot's
high AUROC and 7/100 exact top-five recoveries persisted on Ubuntu.

### Stage 9 observations

The [first hosted run](https://github.com/allen6711/stat-xai/actions/runs/49673546915)
tested the PR merge for `4f632d7`. Local macOS 15.0 arm64 and both hosted
platforms passed all 285 tests twice, including warnings as errors. Local
replay took 108.08 s with no scientific differences and no cached tasks.
Hosted macOS 15.8.3 arm64 took 167.91 s and failed strict comparison
with 5,723 differences, all in biomedical logistic results, training
correlations and derived reporting cells. All 698 rankings were unchanged.
The pilot, simulation and analytical fields matched exactly. All 5,723
differences met the portable limits when rechecked against the saved
[Mac comparison](https://github.com/allen6711/stat-xai/actions/runs/49673546915/job/153003769166).
Ubuntu 24.04 x86_64 completed the computations in 245.77 s and failed
strict comparison with 31,775 differences. The [Linux job](https://github.com/allen6711/stat-xai/actions/runs/49673546915/job/153003768577)
retained the original evidence.

With archived inputs all 8,793 scientific table fields matched. All 23
local and hosted Mac files were byte-identical. On hosted Linux, seven CSVs and eight
SVGs were identical. All eight PNGs differed despite valid PNG structure,
resolution and identical vector counterparts. Rasterization, compression
or metadata may vary. These checks do not isolate the source of the bytes.

With fresh Linux inputs, exact matches included 285/3,030 pilot scores,
8,066/17,199 biomedical scores, 167/900 fixed-fit scores, 32,344/39,936
simulation values, 35/35 primary analytical values and 5,748/8,793
scientific reporting cells. No mismatches were accepted by tolerance.
Identifiers, draws, iterations, counts and discrete agreement measures
matched. Reconstructing 698 vectors from the differences showed nine
changed orderings, all in forests. All 2,094 top-3, top-5 and top-10
sets were unchanged, including the pilot's 7/100 exact top-five recoveries.

Forest changes were concentrated in original fits 0 and 6 and injected
fits 11 and 18. AUROC dropped by 1/4,770 for original 6 and injected 18.
For the latter, permutation importance of `smoothness error`
changed sign and permutation versus SAGE Kendall tau-b increased by
0.0172043. The main pilot finding holds. Individual forest scores and
rank correlations cannot be treated as platform invariant.

The table partitions mismatched fields from the initial runs, including
derived summaries. Mac rows describe hosted macOS. Other rows describe Linux.
Expected, observed and relative errors refer to the largest absolute
difference in each group. The final column gives the largest relative
difference anywhere in the group. Very small denominators can magnify
relative errors. Diagnostic fields include baselines and reconstruction
or efficiency residuals.

| Category | Count | Expected | Observed | Max absolute | Relative at max | Max relative |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mac biomedical table | 3 | 0.07393754385412495 | 0.0739375438541249 | 4.163e-17 | 5.631e-16 | 5.631e-16 |
| Mac features table | 831 | 0.13898173453738816 | 0.13898173453751883 | 1.307e-13 | 9.402e-13 | 2.422e-12 |
| Mac training pairs | 88 | 0.9934768753553381 | 0.9934768753553398 | 1.665e-15 | 1.676e-15 | 1.676e-15 |
| Mac logistic diagnostics | 60 | 0.42444212776263157 | 0.42444212776261736 | 1.421e-14 | 3.348e-14 | 3 |
| Mac logistic importance and summaries | 4078 | 0.13898173453738816 | 0.13898173453751883 | 1.307e-13 | 9.402e-13 | 1.988e-11 |
| Mac logistic parameters | 623 | -46.834874952199435 | -46.8348749522227 | 2.326e-11 | 4.967e-13 | 1.587e-12 |
| Mac logistic prediction and risk | 40 | 0.08696383524471558 | 0.0869638352447149 | 6.8e-16 | 7.819e-15 | 1.096e-14 |
| Analytical sample correlations | 7 | 0.9008964120109781 | 0.9008964120109754 | 2.776e-15 | 3.081e-15 | 4.257e-15 |
| Report biomedical | 42 | 0.7937931034482759 | 0.7940229885057473 | 0.0002299 | 0.0002896 | 0.002729 |
| Report features | 2826 | 0.03447431692519794 | 0.033561860200107464 | 0.0009125 | 0.02647 | 0.4236 |
| Report fixed_fit | 4 | 0.9540229885057472 | 0.9494252873563218 | 0.004598 | 0.004819 | 0.004819 |
| Report pilot | 131 | 0.016321053236607302 | 0.016321053236613883 | 6.582e-15 | 4.033e-13 | 4.176e-13 |
| Report simulation | 42 | 0.26310565604580183 | 0.26310565604580194 | 1.11e-16 | 4.22e-16 | 6.422e-16 |
| Simulation datasets | 7409 | 0.7575083257792621 | 0.7575083257793014 | 3.93e-14 | 5.188e-14 | 5.725e-13 |
| Simulation settings | 183 | 0.17299607302605297 | 0.17299607302605421 | 1.249e-15 | 7.22e-15 | 7.22e-15 |
| Training pairs and proxy correlations | 62 | 0.9876448784564779 | 0.9876448784564792 | 1.332e-15 | 1.349e-15 | 1.349e-15 |
| Forest diagnostics | 30 | 1.0733876232293937e-08 | 1.07720750097684e-08 | 3.82e-11 | 0.003559 | 1 |
| Forest importance and summaries | 2364 | 0.059277986673795816 | 0.05741370040519976 | 0.001864 | 0.03145 | 2.72 |
| Forest prediction and risk | 25 | 0.11155261965017563 | 0.1110894184455063 | 0.0004632 | 0.004152 | 0.004152 |
| Forest rank correlations | 52 | 0.8623655913978495 | 0.8795698924731183 | 0.0172 | 0.01995 | 0.01995 |
| Logistic diagnostics | 279 | -0.026280139916551093 | -0.026280139916579515 | 2.842e-14 | 1.081e-12 | 2 |
| Logistic importance and summaries | 9393 | 0.13898173453738816 | 0.13898173453720183 | 1.863e-13 | 1.341e-12 | 9.923e-11 |
| Logistic parameters | 4744 | -46.834874952199435 | -46.83487495216644 | 3.3e-11 | 7.046e-13 | 4.762e-12 |
| Logistic prediction and risk | 202 | 0.0869638352447156 | 0.08696383524471371 | 1.887e-15 | 2.17e-14 | 3.54e-14 |
| XGBoost diagnostics | 124 | 1.3433341239377228e-06 | 1.3580315583183733e-06 | 1.47e-08 | 0.01094 | 2 |
| XGBoost importance and summaries | 3811 | 0.2353905314999678 | 0.23539053909545699 | 7.595e-09 | 3.227e-08 | 2 |
| XGBoost prediction and risk | 45 | 0.11628811381272271 | 0.11628811286715024 | 9.456e-10 | 8.131e-09 | 8.619e-09 |

The Mac used Accelerate and the Linux runner used OpenBLAS. Changes in
reduction order and iterative solver arithmetic are plausible sources
of the correlation, logistic and simulation differences. XGBoost's
margin and loss differences are consistent with finite-precision tree
arithmetic. Neither cause is uniquely established. Report differences
propagate changes in the corresponding fits and summaries. Rendering
times and source provenance are outside these counts.
