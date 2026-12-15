OUT ?= scratch/reproduction
COMPARISON ?= strict
export UV_LOCKED = 1
export OPENBLAS_NUM_THREADS = 1
export OMP_NUM_THREADS = 1
export MKL_NUM_THREADS = 1
export VECLIB_MAXIMUM_THREADS = 1
export NUMEXPR_NUM_THREADS = 1
export MPLBACKEND = Agg
export MPLCONFIGDIR = $(CURDIR)/.cache/matplotlib
export XDG_CACHE_HOME = $(CURDIR)/.cache

STUDIES = reproduce-pilot reproduce-methods reproduce-biomedical reproduce-simulation reproduce-analytical
.PHONY: help install lint format-check test test-strict check build smoke $(STUDIES) figures verify-replay verify-integrity

help:
	@echo "Setup and checks: install check lint format-check test test-strict build"
	@echo "Studies: $(STUDIES)"
	@echo "Validation: smoke figures verify-integrity verify-replay"
	@echo "Set OUT to a new directory for another run. See docs/reproducibility.md."

install:
	uv sync --locked

lint:
	uv run ruff check .

format-check:
	uv run ruff format --check .

test:
	uv run pytest

test-strict:
	uv run pytest -W error

check: lint format-check test
	uv pip check

build:
	uv build

$(STUDIES) figures smoke:
	uv run python -m statxai.reproduce $(@:reproduce-%=%) "$(OUT)"

verify-integrity:
	uv run python -m statxai.integrity

verify-replay: OUT = scratch/full-reproduction
verify-replay:
	uv run python -m statxai.regression "$(OUT)" --comparison "$(COMPARISON)"
