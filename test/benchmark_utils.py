"""Shared tools for the benchmark tests.

The timing benchmarks (the tests that use the ``benchmark`` fixture of
``pytest-benchmark``) are only run if the environment variable ``BENCHMARKS``
is set (see :func:`benchmarks_enabled`). ``test/conftest.py`` skips the others
automatically, so the test modules do not need their own ``skipif``. The
objects that are expensive to build, and the lists of cases that depend on
them, should be created only if :data:`BENCHMARKS` is true, to keep the
import of the module cheap in the regular runs.

* :func:`run_benchmark` times a function: an unmeasured first call, repeated
  calls of the fast functions, and more rounds for the short benchmarks
  (``BENCHMARK_MIN_TIME``).
* :func:`case` makes a case of a parametrized benchmark, with an explicit
  identifier.
* :func:`cold` makes the ``setup`` that gives the benchmark fresh copies of
  the objects that cache their results.
* :func:`test_reference_benchmark` (import it in the module) stores in each
  saved file a measure of the speed of the machine.

See "Writing benchmarks" in ``CONTRIBUTING.rst`` for the structure of a
benchmark module.
"""

import copy
import math
import os
import time
from test.env_flags import env_flag

import numpy as np
import pytest


def benchmarks_enabled() -> bool:
    """Tell whether the environment variable ``BENCHMARKS`` asks for them.

    Unlike ``bool(os.environ.get("BENCHMARKS", 0))``, ``BENCHMARKS=0``,
    ``BENCHMARKS=false``, ``BENCHMARKS=no`` and ``BENCHMARKS=off`` disable
    them.
    """
    return env_flag("BENCHMARKS")


#: True if the benchmarks were requested through ``BENCHMARKS``.
BENCHMARKS = benchmarks_enabled()


def _min_total_time() -> float:
    """Seconds of measurement per benchmark (``BENCHMARK_MIN_TIME``)."""
    try:
        return max(0.0, float(os.environ.get("BENCHMARK_MIN_TIME", "0.02")))
    except ValueError:
        return 0.02


#: Minimum time of the timed rounds of a benchmark, in seconds (see
#: :func:`run_benchmark`). It can be changed with ``BENCHMARK_MIN_TIME``;
#: ``0`` always runs the minimum number of rounds.
MIN_TOTAL_TIME = _min_total_time()


def case(*values):
    """A case of a parametrized benchmark, with an explicit identifier.

    The identifier is the values joined by ``-``, the same that pytest would
    give to strings and numbers, so it does not depend on the position of the
    case in the list::

        @pytest.mark.parametrize(["name", "nbody"], [case("H", 1), case("H", 2)])
    """
    return pytest.param(*values, id="-".join(str(value) for value in values))


def cold(*templates):
    """Make a ``setup`` for :func:`run_benchmark` from objects to copy.

    On each round, the benchmark receives a deep copy of every template, so
    the results that the objects cache (``simplify``, ``to_qutip``,
    ``partial_trace``, ...) are computed again instead of being looked up.

    The copies are as cold as the templates are, and a deep copy also copies
    the caches that are full. So pass snapshots taken when the module is
    imported, before any test runs (``copy.deepcopy(obj)``), and not the
    objects that other tests share and use::

        TEMPLATES = {name: copy.deepcopy(obj) for name, obj in CASES.items()}
        ...
        run_benchmark(benchmark, func, setup=cold(TEMPLATES[name]))
    """

    def setup():
        return tuple(copy.deepcopy(template) for template in templates)

    return setup


def run_benchmark(
    benchmark,
    func,
    *,
    setup=None,
    rounds=3,
    min_round_time=1.0e-3,
    min_total_time=None,
    max_iterations=1000,
    max_rounds=30,
):
    """Time ``func`` with ``benchmark.pedantic``.

    The first call of a function is usually slower than the rest (lazy
    initializations, caches of the objects involved). It is always done
    before measuring, and it is not measured, so those costs do not inflate
    the mean and the standard deviation of a few rounds. Its duration tells
    how to measure: the fast functions are repeated in each round, and there
    are more rounds if the benchmark would be too short, so that the
    statistics do not rest on a few samples near the resolution of the clock.
    The statistics are always per call of ``func``.

    Parameters
    ----------
    benchmark :
        The ``benchmark`` fixture.
    func : callable
        The function to time.
    setup : callable, optional
        If given, it is called before every round (it is not timed) and must
        return the tuple of positional arguments for ``func``; every round
        runs ``func`` once. Use it when the cost to measure is lost after the
        first call because the object caches its result (see :func:`cold`).
    rounds : int
        Minimum number of timed rounds.
    min_round_time : float
        Without ``setup``, a round runs ``func`` as many times as needed for
        it to last at least this many seconds (up to ``max_iterations``).
    min_total_time : float, optional
        Rounds are added (up to ``max_rounds``) until the timed rounds add
        up to this many seconds. By default, ``BENCHMARK_MIN_TIME``
        (:data:`MIN_TOTAL_TIME`, 0.02 s).
    max_iterations : int
        Upper limit of the calls in a round.
    max_rounds : int
        Upper limit of the rounds that are added to reach ``min_total_time``.

    Returns
    -------
    object
        The value returned by ``func``.
    """
    if setup is not None:
        pedantic_setup = lambda: (tuple(setup()), {})  # noqa: E731
    else:
        pedantic_setup = None

    if getattr(benchmark, "disabled", False):
        extra = {} if pedantic_setup is None else {"setup": pedantic_setup}
        return benchmark.pedantic(func, rounds=1, iterations=1, **extra)

    # The probe is the warm-up, and tells how long a call lasts.
    args = () if setup is None else tuple(setup())
    start = time.perf_counter()
    func(*args)
    probe = max(time.perf_counter() - start, 1.0e-9)

    if setup is None:
        iterations = min(max_iterations, max(1, math.ceil(min_round_time / probe)))
    else:
        iterations = 1
    if min_total_time is None:
        min_total_time = MIN_TOTAL_TIME
    wanted = math.ceil(min_total_time / (probe * iterations))
    rounds = max(rounds, min(max_rounds, wanted))

    if setup is None:
        return benchmark.pedantic(
            func, rounds=rounds, iterations=iterations, warmup_rounds=0
        )
    return benchmark.pedantic(
        func,
        setup=pedantic_setup,
        rounds=rounds,
        iterations=1,
        warmup_rounds=0,
    )


#: Sizes of the parts of the reference task. Each part takes about a third of the
#: time: integer arithmetic in pure Python, a product of complex matrices and
#: the diagonalization of a Hermitian matrix.
REFERENCE_INTEGERS = 10000
REFERENCE_PRODUCT_DIM = 128
REFERENCE_EIGH_DIM = 56


def _random_matrix(dim: int, seed: int) -> np.ndarray:
    """A reproducible complex matrix of size ``dim x dim``."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))


_REFERENCE_A = _random_matrix(REFERENCE_PRODUCT_DIM, 1)
_REFERENCE_B = _random_matrix(REFERENCE_PRODUCT_DIM, 2)
_REFERENCE_H = _random_matrix(REFERENCE_EIGH_DIM, 3)
_REFERENCE_H = _REFERENCE_H + _REFERENCE_H.conj().T


def _reference_task():
    total = sum([i**2 for i in range(REFERENCE_INTEGERS)])
    product = _REFERENCE_A @ _REFERENCE_B
    eigenvalues, _ = np.linalg.eigh(_REFERENCE_H)
    return total, product, eigenvalues


@pytest.mark.benchmark(group="reference", min_rounds=10, max_time=0.5)
def test_reference_benchmark(benchmark):
    """Baseline: integer arithmetic, a matrix product and a diagonalization.

    The task takes about a millisecond, with similar shares of pure Python and
    of BLAS/LAPACK, so it is only a rough indicator of the speed of the
    machine. The linear algebra depends on the number of threads of BLAS:
    compare only runs with the same configuration. Import this function in the
    benchmark modules (``from test.benchmark_utils import
    test_reference_benchmark``) so that every saved file has the measure.
    """
    total, product, eigenvalues = benchmark(_reference_task)
    n = REFERENCE_INTEGERS
    assert total == (n - 1) * n * (2 * n - 1) // 6
    assert product.shape == (REFERENCE_PRODUCT_DIM, REFERENCE_PRODUCT_DIM)
    np.testing.assert_allclose(eigenvalues.sum(), np.trace(_REFERENCE_H).real)
