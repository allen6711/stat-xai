# Changelog

## 1.0.0 (proposed, unreleased)

- Bootstrap refitting and reference-relative ranking metrics for global feature attribution.
- Logistic regression, random forest and XGBoost with interventional Shapley, permutation importance and marginal SAGE on the WDBC data. The paired study includes a reduced sample, an injected proxy and fixed-fit attribution controls.
- A 24-setting Gaussian simulation of training size, dependence and an omitted interaction, plus a two-feature analytical benchmark for conditional and interventional games.
- [Technical report](reports/technical_report.md), [evidence audit](reports/cv_evidence_audit.md), [seven statistical tables and eight figure pairs](docs/results.md).
- Locked installation, Make targets, historical checksum and source verification, fresh scientific replay, hosted software checks and a separate strict Ubuntu diagnostic.

### Known limitations

The study uses one biomedical split and finite attribution budgets. It establishes no population confidence coverage or clinical utility. The pilot lacks a recorded source revision. Hosted macOS required field-specific tolerances. Strict Ubuntu comparison found changed forest splits and rankings. See [limitations](docs/limitations.md) and [reproduction evidence](docs/reproducibility.md).

### Pending approval

The package remains at 0.1.0. After release approval, update the project version in [pyproject.toml](pyproject.toml) and the editable `statxai` entry in [uv.lock](uv.lock) together. [The package initializer](src/statxai/__init__.py) has no separate version field. Keep numerical dependencies and historical run metadata unchanged. Verify the lock, distributions and validation results before tagging.
