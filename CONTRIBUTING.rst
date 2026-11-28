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

Threads of BLAS and benchmarks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The threads of **all** the BLAS libraries loaded in the process add up. A
process can hold several of them: the wheels of ``numpy`` and ``scipy`` ship
each its own OpenBLAS, and every one starts a pool with as many threads as
CPUs. When the total exceeds the CPUs, the calls that are short and frequent
(DMRG, RPA, exact Gibbs states of a few sites, projections with small
matrices) can get two orders of magnitude slower, while the large dense
operations do not notice. With a single BLAS library, the default number of
threads is adequate.

Every benchmark stores the pools it ran with in ``extra_info["blas"]`` of the
JSON files (libraries, threads, available CPUs), and the first one warns if
the total exceeds the CPUs or if there is more than one BLAS library. To see
the pools::

    python -c "from threadpoolctl import threadpool_info as t; [print(p['filepath'], p['num_threads']) for p in t()]"

To fix the number of threads of a run (``OPENBLAS_NUM_THREADS``,
``MKL_NUM_THREADS`` and ``OMP_NUM_THREADS``), and to compare two settings on
the same commit, pass explicit files to the comparison tool::

    make benchmark-dense THREADS=1 BENCHMARK_FILE=bench_t1
    make benchmark-dense THREADS=4 BENCHMARK_FILE=bench_t4
    python tools/compare_benchmarks.py <json of t1> <json of t4>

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
