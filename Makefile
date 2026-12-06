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

# Length of the chain of the benchmarks (CHAIN_SIZE of test/helper.py). The
# results of different sizes cannot be compared. It is not called CHAIN_SIZE
# so that a CHAIN_SIZE exported in the shell for the regular tests is ignored.
BENCHMARK_CHAIN_SIZE ?= 20
# Length of the chain of benchmark-check, that only tests that the benchmarks
# run, so it can be shorter.
BENCHMARK_CHECK_CHAIN_SIZE ?= 10
BENCHMARK_FILE := bench_$(shell date +%Y%m%d)_$(shell git rev-parse --short HEAD)
CURRENT_GIT_BRANCH := $(shell git rev-parse --abbrev-ref HEAD)

.PHONY: \
    all \
    benchmark \
    benchmark-check \
    benchmark-clean\
    benchmark-expect \
    benchmark-operators \
    benchmark-scaling \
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


# The sets of benchmarks, each in its own target (benchmark-<set>). To add one,
# put its name in BENCHMARK_SETS and define BENCHMARK_FILES_<set> (the test
# file) and, if needed, BENCHMARK_OPTIONS_<set> (options of pytest). The tools
# that compare the results and set the references read these definitions
# (tools/benchmark_sets.py), and test/test_benchmark_sets.py checks that every
# test/<subject>/test_*_benchmarks.py is a set.
BENCHMARK_SETS = expect commutators gram projections operators orthogonalize pauli covariance evolution correlations io gaussian models meanfield mps rpa
BENCHMARK_FILES_expect = test/states/test_expect_benchmarks.py
BENCHMARK_FILES_commutators = test/basic_operators/test_operator_functions_benchmarks.py
BENCHMARK_FILES_gram = test/scalar_product/test_gram_benchmarks.py
BENCHMARK_FILES_projections = test/states/test_projections_benchmarks.py
BENCHMARK_FILES_operators = test/basic_operators/test_operator_methods_benchmarks.py
BENCHMARK_FILES_orthogonalize = test/scalar_product/test_orthogonalize_benchmarks.py
BENCHMARK_FILES_pauli = test/pauli/test_pauli_benchmarks.py
BENCHMARK_FILES_covariance = test/scalar_product/test_covariance_benchmarks.py
BENCHMARK_FILES_evolution = test/evolution/test_evolution_benchmarks.py
BENCHMARK_FILES_correlations = test/correlations/test_correlations_benchmarks.py
BENCHMARK_FILES_io = test/io/test_io_benchmarks.py
BENCHMARK_FILES_gaussian = test/gaussian/test_gaussian_benchmarks.py
BENCHMARK_FILES_models = test/models/test_model_benchmarks.py
BENCHMARK_FILES_meanfield = test/meanfield/test_meanfield_benchmarks.py
BENCHMARK_FILES_mps = test/mps/test_mps_benchmarks.py
BENCHMARK_FILES_rpa = test/meanfield/test_rpa_benchmarks.py
BENCHMARK_FILES_dense = test/dense/test_dense_benchmarks.py
BENCHMARK_OPTIONS_expect = -x
BENCHMARK_OPTIONS_projections = -s -x

# The benchmarks are not profiled: the profiler multiplies by 2.5 to 3 the time of
# the cases of pure Python, and not equally for all of them, and pytest-benchmark
# saves the times that it measures. To look for the hotspots, set
# BENCHMARK_PROFILE=1 (for instance, "make benchmark-gram BENCHMARK_PROFILE=1"):
# it adds --profile-svg, moves the profiles to prof/<branch>, and saves the
# results with the suffix _profiled (and "profiled" in their extra_info), so
# they are not compared with the others.
ifneq ($(BENCHMARK_PROFILE),)
BENCHMARK_PROFILE_FLAGS = --profile-svg
BENCHMARK_SAVE_SUFFIX = _profiled
define benchmark_profile_files
	mkdir -p "prof/$(CURRENT_GIT_BRANCH)"
	-mv prof/*.prof  "prof/$(CURRENT_GIT_BRANCH)"
	-mv prof/*.svg  "prof/$(CURRENT_GIT_BRANCH)"
	-mv prof/*.png  "prof/$(CURRENT_GIT_BRANCH)"
endef
else
BENCHMARK_PROFILE_FLAGS =
BENCHMARK_SAVE_SUFFIX =
define benchmark_profile_files
endef
endif

define benchmark_set
	$(THREADS_ENV) PYTHONOPTIMIZE=TRUE BENCHMARKS=1 QALMA_ALLTESTS=1 CHAIN_SIZE=$(BENCHMARK_CHAIN_SIZE) pytest $(BENCHMARK_OPTIONS_$(1)) --benchmark-enable $(BENCHMARK_PROFILE_FLAGS) --benchmark-save="$(1)_$(BENCHMARK_FILE)$(BENCHMARK_SAVE_SUFFIX)" --benchmark-columns=min $(BENCHMARK_FILES_$(1))
	$(benchmark_profile_files)
endef

benchmark: $(addprefix benchmark-,$(BENCHMARK_SETS)) benchmark-dense

$(addprefix benchmark-,$(BENCHMARK_SETS)): benchmark-%:
	$(call benchmark_set,$*)

# Run every benchmark case with short chains, and project its cost to the
# BENCHMARK_CHAIN_SIZE of the long runs (see tools/benchmark_scaling.py), to find
# the cases that will not be feasible. A new set of benchmarks should pass it
# before the long runs. BENCHMARK_SCALING_OPTIONS are other options of the tool,
# for instance "--timeout 900 --max-call-time 30 --memory-gb 8".
BENCHMARK_SCALING_SIZES ?= 10 12 14
BENCHMARK_SCALING_OPTIONS ?=
benchmark-scaling:
	$(PYTHON) tools/benchmark_scaling.py --sizes $(BENCHMARK_SCALING_SIZES) --target-size $(BENCHMARK_CHAIN_SIZE) $(BENCHMARK_SCALING_OPTIONS) $(foreach set,$(BENCHMARK_SETS),$(BENCHMARK_FILES_$(set)))

# Check that the benchmarks run: each test is executed once, without timing,
# on a short chain (between 40 seconds and a couple of minutes, depending on the
# machine). It does not save results.
benchmark-check:
	BENCHMARKS=1 QALMA_ALLTESTS=1 CHAIN_SIZE=$(BENCHMARK_CHECK_CHAIN_SIZE) pytest -q --benchmark-disable $(PYTEST_OPTIONS) $(foreach set,$(BENCHMARK_SETS) dense,$(BENCHMARK_FILES_$(set)))

benchmark-dense:
	$(THREADS_ENV) PYTHONOPTIMIZE=TRUE BENCHMARKS=1 pytest -x --benchmark-enable --benchmark-save="dense_$(BENCHMARK_FILE)" --benchmark-columns=min,median,mean $(BENCHMARK_FILES_dense)

# The benchmarks of the dashboard (test/dashboard_benchmarks.py), run by the
# workflow .github/workflows/benchmark.yml, which publishes the results. They
# are few, and small enough for a runner of GitHub (BENCHMARK_DASHBOARD_CHAIN_SIZE),
# and the results are written in BENCHMARK_DASHBOARD_JSON.
BENCHMARK_DASHBOARD_CHAIN_SIZE ?= 10
BENCHMARK_DASHBOARD_JSON ?= output.json
benchmark-dashboard:
	$(THREADS_ENV) PYTHONOPTIMIZE=TRUE BENCHMARKS=1 QALMA_ALLTESTS=1 CHAIN_SIZE=$(BENCHMARK_DASHBOARD_CHAIN_SIZE) pytest -m dashboard --benchmark-enable --benchmark-json="$(BENCHMARK_DASHBOARD_JSON)" --benchmark-columns=min,median,mean $$($(PYTHON) -c "from test.dashboard_benchmarks import FILES; print(*FILES)")

benchmark-set-reference:
	$(PYTHON) tools/set_benchmark_reference.py

benchmark-clean:
	rm -R .benchmarks

benchmark-show:
	$(PYTHON) tools/compare_benchmarks.py


mypy:
	mypy --install-types --non-interactive qalma
