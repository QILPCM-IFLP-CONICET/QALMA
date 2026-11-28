# A GNU Makefile to run various tasks - compatibility for us old-timers.

# Note: This makefile include remake-style target comments.
# These comments before the targets start with #:
# remake --tasks to shows the targets and the comments


GIT2CL ?= admin-tools/git2cl
PYTHON ?= python3
PIP ?= pip3
BASH ?= bash
RM  ?= rm
PYTEST_OPTIONS ?=
DOCTEST_OPTIONS ?=
PYTEST_WORKERS ?=
# Number of threads of the BLAS libraries for the benchmarks, e.g.
# `make benchmark-dense THREADS=4`. If empty, the environment is not modified.
# The threads of all the BLAS libraries loaded add up (see test/conftest.py).
THREADS ?=
THREADS_ENV = $(if $(THREADS),OPENBLAS_NUM_THREADS=$(THREADS) MKL_NUM_THREADS=$(THREADS) OMP_NUM_THREADS=$(THREADS))


SPHINXOPTS    =
SPHINXBUILD   = sphinx-build
SOURCEDIR     = docs
BUILDDIR      = docs/_build

BENCHMARK_FILE := bench_$(shell date +%Y%m%d)_$(shell git rev-parse --short HEAD)
CURRENT_GIT_BRANCH := $(shell git rev-parse --abbrev-ref HEAD)

.PHONY: \
    all \
    benchmark \
    benchmark-clean\
    benchmark-expect \
    benchmark-commutators \
    benchmark-dense \
    benchmark-gram \
    benchmark-projections \
    benchmark-show \
    benchmark-set-reference \
    check_pre_commit \
    conventions \
    develop \
    docs\
    docs-clean\
    install \
    mypy \
    pytest \
    pytest-ll



all: develop check_pre_commit
	$(PIP) install -e .[dev]

check_pre_commit: conventions mypy pytest

conventions:
	ruff check --fix qalma
	ruff check --fix test
	ruff check --fix tools
	isort qalma
	isort test
	isort tools
	black qalma
	black test
	black tools


install:
	$(PIP) install -e .

pytest:
	QALMA_ALLTESTS=1 $(PYTHON) -m pytest $(PYTEST_OPTIONS) $(PYTEST_WORKERS) test

pytest-ll:
	QALMA_HEAVY_LOWLEVELTESTS=1 QALMA_ALLTESTS=1 $(PYTHON) -m pytest $(PYTEST_OPTIONS) $(PYTEST_WORKERS) test

cprofile:
	QALMA_ALLTESTS=1 $(PYTHON) -m cProfile -o output.stats -m pytest $(PYTEST_OPTIONS) $(PYTEST_WORKERS) test

codespell:
	codespell -L parms,fro,coo,indx,ket test
	codespell -L parms,fro,coo,indx,ket qalma



docs:
	$(SPHINXBUILD) -b html $(SPHINXOPTS) $(SOURCEDIR) $(BUILDDIR)/html

docs-clean:
	rm -rf $(BUILDDIR)


benchmark: benchmark-expect benchmark-commutators benchmark-gram benchmark-projections benchmark-dense

benchmark-expect:
	$(THREADS_ENV) PYTHONOPTIMIZE=TRUE BENCHMARKS=1 QALMA_ALLTESTS=1 CHAIN_SIZE=20 pytest -x --benchmark-enable --profile-svg --benchmark-save="expect_$(BENCHMARK_FILE)" --benchmark-columns=min test/states/test_expect_benchmark.py
	mkdir -p "prof/$(CURRENT_GIT_BRANCH)"
	-mv prof/*.prof  "prof/$(CURRENT_GIT_BRANCH)"
	-mv prof/*.svg  "prof/$(CURRENT_GIT_BRANCH)"
	-mv prof/*.png  "prof/$(CURRENT_GIT_BRANCH)"

benchmark-gram:
	$(THREADS_ENV) PYTHONOPTIMIZE=TRUE BENCHMARKS=1 QALMA_ALLTESTS=1 CHAIN_SIZE=20 pytest --benchmark-enable --profile-svg --benchmark-save="gram_$(BENCHMARK_FILE)" --benchmark-columns=min test/scalar_product/test_gram.py
	mkdir -p "prof/$(CURRENT_GIT_BRANCH)"
	-mv prof/*.prof  "prof/$(CURRENT_GIT_BRANCH)"
	-mv prof/*.svg  "prof/$(CURRENT_GIT_BRANCH)"
	-mv prof/*.png  "prof/$(CURRENT_GIT_BRANCH)"

benchmark-commutators:
	$(THREADS_ENV) PYTHONOPTIMIZE=TRUE BENCHMARKS=1 QALMA_ALLTESTS=1 CHAIN_SIZE=20 pytest --benchmark-enable --profile-svg --benchmark-save="commutators_$(BENCHMARK_FILE)" --benchmark-columns=min test/basic_operators/test_operator_functions_benchmarks.py
	mkdir -p "prof/$(CURRENT_GIT_BRANCH)"
	-mv prof/*.prof  "prof/$(CURRENT_GIT_BRANCH)"
	-mv prof/*.svg  "prof/$(CURRENT_GIT_BRANCH)"
	-mv prof/*.png  "prof/$(CURRENT_GIT_BRANCH)"

benchmark-projections:
	$(THREADS_ENV) PYTHONOPTIMIZE=TRUE BENCHMARKS=1 QALMA_ALLTESTS=1 CHAIN_SIZE=20 pytest -s --ff -x --benchmark-enable --profile-svg --benchmark-save="projections_$(BENCHMARK_FILE)" --benchmark-columns=min test/states/test_projections_benchmark.py
	mkdir -p "prof/$(CURRENT_GIT_BRANCH)"
	-mv prof/*.prof  "prof/$(CURRENT_GIT_BRANCH)"
	-mv prof/*.svg  "prof/$(CURRENT_GIT_BRANCH)"
	-mv prof/*.png  "prof/$(CURRENT_GIT_BRANCH)"


benchmark-dense:
	$(THREADS_ENV) PYTHONOPTIMIZE=TRUE BENCHMARKS=1 pytest -x --benchmark-enable --benchmark-save="dense_$(BENCHMARK_FILE)" --benchmark-columns=min,median,mean test/dense/test_dense_benchmarks.py

benchmark-set-reference:
	$(PYTHON) tools/set_benchmark_reference.py

benchmark-clean:
	rm -R .benchmarks

benchmark-show:
	$(PYTHON) tools/compare_benchmarks.py


mypy:
	mypy --install-types --non-interactive qalma
