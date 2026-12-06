Contributing to QALMA
=====================

Bug reports, feature requests and pull requests are welcome in the
`GitHub repository <https://github.com/QILPCM-IFLP-CONICET/QALMA>`_.

Development setup
-----------------

QALMA needs Python 3.11 or newer. In a virtual environment::

    git clone https://github.com/QILPCM-IFLP-CONICET/QALMA.git
    cd QALMA
    pip install -e ".[dev]"

Running the tests
-----------------

::

    python -m pytest test                    # default suite (a few minutes)
    QALMA_ALLTESTS=1 python -m pytest test   # full suite, as run by the CI

The benchmarks need the ``bench`` extra and are run through the
``make benchmark-*`` targets. ``make benchmark-dense`` (not part of
``make benchmark``) covers the code paths that use dense linear algebra, and
it is the one sensitive to the number of BLAS threads.

``make benchmark-check`` only checks that the benchmarks run: it executes every
test once, without timing and without saving anything, on a chain of
``BENCHMARK_CHECK_CHAIN_SIZE`` sites (10 by default). It takes between 40 seconds
(a desktop with 6 cores) and two minutes (a laptop with 4 cores).
Run it after changing the code that the benchmarks use, before the long runs;
``PYTEST_OPTIONS='-k expression'`` restricts it.

The other targets use a chain of ``BENCHMARK_CHAIN_SIZE`` sites (20 by
default), for instance ``make benchmark-gram BENCHMARK_CHAIN_SIZE=10``. The
times of different sizes cannot be compared: the size is stored in
``extra_info["chain_size"]`` of every benchmark, and
``tools/compare_benchmarks.py`` does not compare files with different sizes
(exit status 3). Files saved before it was recorded only produce a warning, so
regenerate the reference if you change the size.

The benchmarks are not profiled: the profiler multiplies by 2.5 to 3 the time
of the cases of pure Python (and not by the same factor in all of them), and
``pytest-benchmark`` saves the times that it measures. To look for the
hotspots, add ``BENCHMARK_PROFILE=1`` to a target (for instance, ``make
benchmark-gram BENCHMARK_PROFILE=1``): it runs with ``--profile-svg``, moves
the profiles to ``prof/<branch>`` (ignored by git), and saves the results with
the suffix ``_profiled`` and ``extra_info["profiled"]``. The search of
``tools/compare_benchmarks.py`` does not find those files, and the tool does
not compare a profiled file with one that is not (exit status 3).

Threads of BLAS and benchmarks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The threads of **all** the BLAS libraries loaded in the process add up. A
process can hold several of them: the wheels of ``numpy`` and ``scipy`` ship
each its own OpenBLAS, and every one starts a pool with as many threads as
CPUs. When the total exceeds the CPUs, the calls that are short and frequent
(DMRG, RPA, exact Gibbs states of a few sites, projections with small
matrices) can get two orders of magnitude slower, while the large dense
operations do not notice. A single library is not always enough: OpenBLAS
starts one thread per logical CPU, and in the machines measured (a desktop with
6 cores and 12 logical CPUs and a laptop with 4 and 8) the short calls were
slower with the threads on the SMT siblings of the cores. The rule is to keep
the threads of all the libraries at or below the physical cores (see
``docs/user/configuration.rst``).

Every benchmark stores the pools it ran with in ``extra_info["blas"]`` of the
JSON files (libraries, threads, available CPUs, physical cores on Linux), and
the first one warns if the total exceeds the CPUs, if a pool has more threads
than physical cores, or if there is more than one BLAS library. To see
the pools::

    python -c "from threadpoolctl import threadpool_info as t; [print(p['filepath'], p['num_threads']) for p in t()]"

To fix the number of threads of a run (``OPENBLAS_NUM_THREADS``,
``MKL_NUM_THREADS`` and ``OMP_NUM_THREADS``), and to compare two settings on
the same commit, pass explicit files to the comparison tool::

    make benchmark-dense THREADS=1 BENCHMARK_FILE=bench_t1
    make benchmark-dense THREADS=4 BENCHMARK_FILE=bench_t4
    python tools/compare_benchmarks.py <json of t1> <json of t4>

Reproducibility of the comparison
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``tools/compare_benchmarks.py`` flags the changes of the chosen statistic
(``--stat``, the minimum of the rounds by default) beyond a tolerance (the
``--threshold`` of 5%, plus the spread of the rounds if ``--spread stddev`` or
``--spread iqr`` is given; none by default). To know how many of those flags are false
alarms on a machine, run a set three times on the same commit, without changing
the code, and give the files to ``tools/benchmark_reproducibility.py``::

    for i in 1 2 3; do make benchmark-gaussian; done
    python tools/benchmark_reproducibility.py .benchmarks/*/*_gaussian_bench_*_$(git rev-parse --short HEAD).json

It prints the spread of the mean, the median and the minimum across the runs,
and the fraction of the benchmarks that the comparison flags as slower for
each statistic and each tolerance (standard deviation, interquartile range or
none), with the same code and with a synthetic slowdown. It also prints the
conditions of each file and its speed factor (the median time relative to the
first file): if they differ, the runs were made at different speeds of the
machine (power profile, temperature of a laptop, other jobs), and
``--correct-drift`` divides the times of each run by its factor, and
``--drop-slow 0.2`` discards the runs whose factor differs from the median one
by more than 20% (a single run made while the machine was busy spoils all the
pairs that include it).

Writing benchmarks
~~~~~~~~~~~~~~~~~~

A benchmark module is ``test_<subject>_benchmarks.py`` in the directory of the
tests of the same subject. It has the following structure (see
``test/basic_operators/test_operator_methods_benchmarks.py``):

#. A docstring that says *what is measured*, the *inputs* and *how*.
#. The inputs: names (``pytest.param(..., id=...)``) that are known without
   building anything, and the objects built from them. Give an explicit
   identifier to every case, instead of parametrizing with objects: the
   identifiers of the latter are positional (``op10``, ``basis44``) and
   change when a case is added, and the saved files are compared by
   identifier. ``case(*values)`` of ``test/benchmark_utils.py`` makes them.
   Build the objects lazily: a function with ``functools.lru_cache`` that
   builds the object the first time that a test asks for it, so collecting the
   tests is cheap (``pytest --collect-only`` of the projections took more than
   50 s with ``CHAIN_SIZE=20`` when it built everything at import) and a run
   of a subset builds only what it uses. Do not modify the dictionaries of
   ``test.helper``, which the other tests share: keep your own.
#. ``@pytest.mark.benchmark(group="bench_<subject>")`` and one test per
   function of the library, ``test_<function>_benchmark``, over the cases.
   The body only prepares the arguments and calls ``run_benchmark``; the
   checks go outside of the function that is timed.
#. The module is named ``test_<subject>_benchmarks.py``, and is a new set in the
   ``Makefile`` (``BENCHMARK_SETS`` and ``BENCHMARK_FILES_<set>``). That is the
   only list: ``tools/compare_benchmarks.py`` and
   ``tools/set_benchmark_reference.py`` read it, and
   ``test/test_benchmark_sets.py`` fails if a module is not registered.

A test that runs a slow case to check its result (a free energy, say) but does
not time it is not a benchmark: it does not use the ``benchmark`` fixture, and
its file and tests do not have ``benchmark`` in the name (for instance
``test/meanfield/test_symmetry_breaking_large.py``).

The helpers are in ``test/benchmark_utils.py``:

* ``BENCHMARKS`` is true if the environment variable ``BENCHMARKS`` asks for
  the benchmarks (``BENCHMARKS=0``, ``false``, ``no`` and ``off`` do not).
  The tests that use the ``benchmark`` fixture are skipped by
  ``test/conftest.py`` otherwise, so they do not need a ``skipif``. Build the
  expensive objects, and the lists of cases that depend on them, only
  ``if BENCHMARKS:``.
* ``run_benchmark(benchmark, func)`` times ``func``. It makes one call that
  is not measured (the first call is usually the slowest), repeats the fast
  functions in each round, so the times are per call and not close to the
  resolution of the clock, and adds rounds until the benchmark lasts
  ``BENCHMARK_MIN_TIME`` seconds (0.02 by default; ``0`` runs only the
  minimum number of rounds). Raise it to reduce the noise of the comparisons.
* The objects cache their results (``simplify``, ``to_qutip``,
  ``partial_trace``, ...), so timing repeated calls on the same object times
  the cache. To measure the computation, pass ``setup=cold(template)``: every
  round receives a deep copy. A deep copy also copies the caches that are
  full, so the templates must be snapshots taken when the module is imported
  (``copy.deepcopy``), not objects shared with other tests.
* ``from test.benchmark_utils import test_reference_benchmark`` adds a
  measure of the speed of the machine to the saved file.

Sizes: the benchmarks of the cost that grows polynomially with the number of
sites use the chain of ``CHAIN_SIZE`` (``test.helper``), to see how the
algorithms scale. The ones that are exponential (``norm`` or ``to_qutip`` of
the whole system, ``expm``, an operator that is a dense block over the whole
chain, ...) do not fit in a chain of 20 sites, where they need all the memory:
they are dense benchmarks, with their own sizes, or use an object of fixed
size. Be careful with the objects of ``test.helper``: they are made for the
size of the chain, and some of them are exponential even for methods that look
cheap (``to_qutip(block)`` covers the block and also all the sites where the
operator acts, so for an operator that acts on the whole chain it returns the
operator of the whole system). Leave out the cases that take
less than a few microseconds (the method returns the operator itself): they
cannot be measured and only produce false regressions.

Do not trust a sample: check all the cases of a new module with ``make
benchmark-scaling`` (or ``python tools/benchmark_scaling.py <module>``). It
runs every case once with chains of 10, 12 and 14 sites
(``BENCHMARK_SCALING_SIZES`` selects others, and ``BENCHMARK_SCALING_OPTIONS``
passes options such as ``--timeout`` and ``--memory-gb``), with a limit of time
and memory, and projects the time of each case to ``BENCHMARK_CHAIN_SIZE``
sites, repeating the growth per site of the last steps. It reports the cases
that fail, that do not finish, or that are projected to take more than 60
seconds per call (``--max-call-time``), and prints the projected total time. A
cost that grows with a high power is accepted if the projection is feasible:
the operator of ``test_projections_benchmarks.py`` has about N**4 terms, and its
projections grow with N**4 to N**5. Sizes below 10 may have other cases
(``test_expect_benchmarks.py`` includes the exact Gibbs states of up to 8
sites).

The dashboard
-------------

The workflow ``.github/workflows/benchmark.yml`` runs ``make
benchmark-dashboard`` on each push to ``master`` and publishes the history of
the results in the GitHub Pages of the repository (branch ``gh-pages``,
directory ``dev/bench``). It does not run the sets of benchmarks: they take too
long for a runner and their results are too noisy to follow there. It runs the
few cases listed in ``test/dashboard_benchmarks.py`` (a mean field with
three-body terms, two MaxEnt evolutions, some projections, DMRG and RPA, with
``BENCHMARK_DASHBOARD_CHAIN_SIZE`` sites, 10 by default, and a reference
benchmark to calibrate the speed of the runner). To add a case, add its
``(module, function, identifier)`` to the list; to see what the workflow will
run, ``make benchmark-dashboard BENCHMARK_DASHBOARD_JSON=/tmp/out.json``
(about 20 seconds). ``test/test_dashboard_benchmarks.py`` checks that the cases
exist: the history of a case that is renamed stops, and the dashboard starts
a new one.

The runners have different CPUs and loads, so the raw series move together
from one run to another. The workflow also publishes a second dashboard
(``dev/bench/normalized``) where each time is divided by that of
``test_reference_benchmark`` in the same run (``tools/normalize_benchmarks.py``,
median by default). That removes what scales the whole run, such as the speed
of the CPU, but not the contention that affects some benchmarks more than
others.

Code conventions
----------------

The CI checks formatting with ``isort`` and ``black``, lints with ``ruff``
and type-checks with ``mypy``. ``make conventions`` applies the formatters,
and ``make mypy`` runs the type checker. To run the checks automatically
before each commit::

    pip install pre-commit
    pre-commit install

Public functions and classes need a docstring (numpy style); the coverage is
checked with ``interrogate``.

Pull requests
-------------

* Open pull requests against ``master``.
* Add or update tests for the behaviour you change.
* Add an entry to ``CHANGES.rst`` for user-visible changes.
* Documentation lives in ``docs/``; build it with
  ``pip install -e ".[docs]"`` and ``make -C docs html``.
* Commit the notebooks in ``docs/examples/`` without outputs: the
  documentation build executes them. Store the outputs only for a notebook
  that is too slow to run in every build. The CI executes all of them
  (``python -m pytest --nbmake docs/examples``), so keep each one running
  in a few minutes, and do not write files from them.

Releasing
---------

1. Check that the CI is green on ``master``.
2. Set the version in ``qalma/version.py`` (e.g. ``1.0.0``), and the version
   and release date in ``CHANGES.rst`` and ``CITATION.cff``. Commit.
3. Create a GitHub release with the tag ``vX.Y.Z``. The *Release* workflow
   checks that the tag matches the package version, builds the
   distributions and publishes them on PyPI.
4. Zenodo archives the release and mints a DOI. Add it to ``CITATION.cff``
   and to the README.
5. Bump ``qalma/version.py`` to the next development version
   (e.g. ``1.1.0.dev0``).

One-time setup before the first release: register the repository and the
``release.yml`` workflow as a trusted publisher of the ``qalma`` project on
PyPI, create the ``pypi`` environment in the repository settings, and enable
the repository in Zenodo.
