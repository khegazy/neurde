.PHONY: help install test test-cov test-slow docs docs-preview docs-clean docs-api docs-shaders

# `uv run` syncs the environment first, and a sync that fails (h5py has no wheel on some
# interpreters) deletes a working .venv. Run in the environment as it is; `uv sync` sets it up.
UV_RUN ?= uv run --no-sync

help:
	@echo "Neurde Framework Build System"
	@echo "----------------------------"
	@echo "make install       - Install package and doc dependencies via uv"
	@echo "make test          - The default suite, in parallel (not slow, not gpu)"
	@echo "make test-cov      - The default suite with branch coverage"
	@echo "make test-slow     - The slow tail, on fewer workers with more threads each"
	@echo "make docs          - Build the complete documentation site"
	@echo "make docs-preview  - Start the live-reloading docs server"
	@echo "make docs-clean    - Clean documentation build artifacts"

install:
	uv venv
	uv pip install -e ".[docs]" quartodoc

# --- Tests ---
# `-n auto` sizes the worker pool to the machine; `tests/conftest.py` pins each worker
# to one torch thread (a worker with a full pool per core made the suite ~10x slower)
# and hides the GPU. `worksteal` hands idle workers a busy one's tests, so no single
# large file bounds the run. Extra pytest arguments: `make test PYTEST_ARGS="tests/io"`.
PYTEST_ARGS ?=
SLOW_WORKERS ?= 8
SLOW_THREADS ?= 4

test:
	$(UV_RUN) pytest -n auto --dist worksteal $(PYTEST_ARGS)

test-cov:
	$(UV_RUN) pytest -n auto --dist worksteal --cov $(PYTEST_ARGS)

# The slow tests are few and large, so each gets several threads rather than one;
# a caller-set OMP_NUM_THREADS is left alone by the conftest.
test-slow:
	OMP_NUM_THREADS=$(SLOW_THREADS) $(UV_RUN) pytest -m slow -n $(SLOW_WORKERS) --dist worksteal $(PYTEST_ARGS)

# --- Documentation Delegation ---
# The -C flag tells Make to cd into the docs folder, run the target, and cd back

docs:
	$(MAKE) -C docs build

docs-preview:
	$(MAKE) -C docs preview

docs-clean:
	$(MAKE) -C docs clean

docs-api:
	$(MAKE) -C docs api

docs-shaders:
	$(MAKE) -C docs shaders
