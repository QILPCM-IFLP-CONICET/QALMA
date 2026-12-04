"""Benchmarks of the Gaussian states of bosonic modes of ``qalma.gaussian``.

What is measured
    The Bogoliubov transformation (``bogoliubov_transformation`` for a stable
    quadratic form and ``bogoliubov_reduced`` for a form with a zero mode),
    the construction of the thermal state from a quadratic form
    (``build_boson_system_from_quadratic_form``) and from its matrix of
    contractions (``build_boson_system_from_correlations``), and the
    quantities of a subset of modes: ``covariance_matrix``,
    ``entropy`` and ``negativity``. The symplectic spectrum is not measured
    alone: it is most of the cost of the other two.

Inputs
    A harmonic chain of ``n`` modes, ``H = sum_i [p_i**2 + k (x_i - x_{i+1})**2
    + gap x_i**2] / 2`` with open ends and ``k = 1``. With ``gap = 0.5`` the
    form is positive definite (``stable``); with ``gap = 0`` the uniform
    displacement does not appear and the form has one zero mode (``free``). The
    states are the thermal states of the stable chain at inverse temperature
    one. The chains have 16, 64 and 256 modes (the matrices have size ``2 n``,
    and the cost of the decompositions grows as its cube). The quantities of
    subsets use subsets of 4 and 16 modes of the chain of 64 modes, and of 16
    and 64 modes of the chain of 256. The Gaussian states do not depend on
    the ``CHAIN_SIZE`` of the spin chain. The matrices are built the first
    time that a test uses them.

How
    All the functions work on matrices and do not keep results, so the
    inputs are shared between rounds without copies. ``test_inputs_are_not_trivial`` checks the number of zero modes of each form and that the
    entropy of the subsets is not zero.
"""

import functools
from test.benchmark_utils import (  # noqa: F401
    BENCHMARKS,
    case,
    run_benchmark,
    test_reference_benchmark,
)

import numpy as np
import pytest

from qalma.gaussian import (
    bogoliubov_reduced,
    bogoliubov_transformation,
    build_boson_system_from_correlations,
    build_boson_system_from_quadratic_form,
    quadrature_map,
)

#: Numbers of modes of the chains.
MODES = (16, 64, 256)

#: Number of modes of each subset, for each chain.
SUBSETS = {64: (4, 16), 256: (16, 64)}

#: Mass term of the chains: with ``stable`` the form is positive definite.
GAPS = {"stable": 0.5, "free": 0.0}


@functools.lru_cache(maxsize=None)
def quadratic_form(n_modes: int, kind: str) -> np.ndarray:
    """The matrix ``[[A, B], [B*, A*]]`` of the harmonic chain."""
    stiffness = np.zeros((n_modes, n_modes))
    for k in range(n_modes - 1):
        stiffness[k, k] += 1.0
        stiffness[k + 1, k + 1] += 1.0
        stiffness[k, k + 1] -= 1.0
        stiffness[k + 1, k] -= 1.0
    stiffness += GAPS[kind] * np.eye(n_modes)
    m_real = np.block(
        [
            [stiffness, np.zeros_like(stiffness)],
            [np.zeros_like(stiffness), np.eye(n_modes)],
        ]
    )
    w_map = quadrature_map(n_modes)
    return w_map @ m_real @ w_map.conj().T


@functools.lru_cache(maxsize=None)
def system(n_modes: int):
    """The thermal state of the stable chain."""
    return build_boson_system_from_quadratic_form(quadratic_form(n_modes, "stable"))


def subset(n_modes: int, size: int) -> tuple:
    """The first ``size`` modes, and the next ``size`` modes."""
    return tuple(range(size)), tuple(range(size, 2 * size))


if BENCHMARKS:
    TRANSFORM_CASES = [case(kind, n) for kind in GAPS for n in MODES]
    BUILD_CASES = [case(n) for n in MODES]
    SUBSET_CASES = [case(n, size) for n in SUBSETS for size in SUBSETS[n]]
else:
    TRANSFORM_CASES = []
    BUILD_CASES = []
    SUBSET_CASES = []


@pytest.mark.skipif(not BENCHMARKS, reason="the inputs are built only for benchmarks")
def test_inputs_are_not_trivial():
    """The stable forms have no zero modes, the free ones have one, and the
    subsets are entangled with the rest of the chain."""
    for n_modes in MODES:
        assert bogoliubov_reduced(quadratic_form(n_modes, "stable"))[2] == 0
        assert bogoliubov_reduced(quadratic_form(n_modes, "free"))[2] == 1
    for n_modes, sizes in SUBSETS.items():
        for size in sizes:
            assert system(n_modes).entropy(range(size)) > 1e-3


@pytest.mark.benchmark(group="bench_gaussian")
@pytest.mark.parametrize(["kind", "n_modes"], TRANSFORM_CASES)
def test_bogoliubov_benchmark(benchmark, kind, n_modes):
    """``bogoliubov_transformation`` of the stable form; ``bogoliubov_reduced``
    of the form with a zero mode."""
    h_mat = quadratic_form(n_modes, kind)
    function = bogoliubov_transformation if kind == "stable" else bogoliubov_reduced
    run_benchmark(benchmark, lambda: function(h_mat))


@pytest.mark.benchmark(group="bench_gaussian")
@pytest.mark.parametrize("n_modes", BUILD_CASES)
def test_build_from_quadratic_form_benchmark(benchmark, n_modes):
    h_mat = quadratic_form(n_modes, "stable")
    run_benchmark(benchmark, lambda: build_boson_system_from_quadratic_form(h_mat))


@pytest.mark.benchmark(group="bench_gaussian")
@pytest.mark.parametrize("n_modes", BUILD_CASES)
def test_build_from_correlations_benchmark(benchmark, n_modes):
    contractions = system(n_modes).contractions
    run_benchmark(benchmark, lambda: build_boson_system_from_correlations(contractions))


@pytest.mark.benchmark(group="bench_gaussian")
@pytest.mark.parametrize(["n_modes", "size"], SUBSET_CASES)
def test_covariance_matrix_benchmark(benchmark, n_modes, size):
    gaussian, modes = system(n_modes), tuple(range(size))
    run_benchmark(benchmark, lambda: gaussian.covariance_matrix(modes))


@pytest.mark.benchmark(group="bench_gaussian")
@pytest.mark.parametrize(["n_modes", "size"], SUBSET_CASES)
def test_entropy_benchmark(benchmark, n_modes, size):
    gaussian, modes = system(n_modes), tuple(range(size))
    run_benchmark(benchmark, lambda: gaussian.entropy(modes))


@pytest.mark.benchmark(group="bench_gaussian")
@pytest.mark.parametrize(["n_modes", "size"], SUBSET_CASES)
def test_negativity_benchmark(benchmark, n_modes, size):
    gaussian = system(n_modes)
    modes_b, modes_c = subset(n_modes, size)
    run_benchmark(benchmark, lambda: gaussian.negativity(modes_b, modes_c))
