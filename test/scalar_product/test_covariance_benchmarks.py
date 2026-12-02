"""Benchmarks of the covariance scalar product between sums of operators.

What is measured
    One evaluation of ``CovariantScalarProductFunction(op_1, op_2)``, the
    covariance scalar product relative to a product Gibbs state or to a
    mixture of product states: the fast kernel (``fast_cov_prod_sp``, that
    visits only the pairs of terms with overlapping supports) and the general
    implementation that the library uses for the terms that the kernel does
    not support (``USE_FAST_KERNEL = False``). ``test_gram_benchmarks.py``
    measures whole Gram matrices of small bases; here the operators are the
    large sums of a Hamiltonian.

Inputs
    Over the chain of ``CHAIN_SIZE`` sites: the total ``Sx``, the Hamiltonian
    of the helper, the square of the Hamiltonian (``210`` terms with
    ``CHAIN_SIZE=20``, products of up to four sites), and two sums of
    dense blocks over windows of three and five sites (the kernel handles
    blocks of up to ``MAX_DENSE_SITES`` sites). The mixture has three product
    states. The general implementation is measured on the pairs where it takes
    less than a few seconds. The operators and the scalar products are built
    the first time that a test uses them.

How
    The scalar product caches the representation of the terms, keyed by the
    identity of the objects, and the operators cache their results, so each
    round receives copies of the scalar product and of the operators (see
    ``cold``): the measurement includes building the data of the kernel. The
    operands and the states are snapshots taken when the module is imported,
    because the objects of ``test.helper`` are shared with the other tests.
    ``test_covariance_paths_agree`` checks that both implementations give the
    same value.
"""

import copy
import functools
from test.benchmark_utils import (  # noqa: F401
    BENCHMARKS,
    case,
    cold,
    run_benchmark,
    test_reference_benchmark,
)
from test.helper import HAMILTONIAN, SITES, SX_TOTAL, SYSTEM, TEST_CASES_STATES

import numpy as np
import pytest

import qalma.scalarprod.covar as covar
from qalma.operators import SumOperator
from qalma.scalarprod import fetch_covar_scalar_product

GIBBS_STATE = "ProductGibbs from One body, hermitian"
MIXTURE_COMPONENTS = (
    ("x semipolarized", 0.6),
    ("first full polarized", 0.3),
    ("gibbs_sz_bar", 0.1),
)

#: Names of the states.
STATES = ("product-gibbs", "mixture")

#: Pairs of operators of the fast kernel.
OPERATOR_PAIRS = (
    ("sx-total", "sx-total"),
    ("hamiltonian", "hamiltonian"),
    ("hamiltonian", "sx-total"),
    ("hamiltonian-squared", "hamiltonian-squared"),
    ("blocks-3", "blocks-3"),
    ("blocks-5", "blocks-5"),
    ("hamiltonian", "blocks-3"),
)

#: Pairs for the general implementation (the square of the Hamiltonian and the
#: blocks of five sites are left out: they are the slow ones).
GENERAL_PAIRS = (
    ("sx-total", "sx-total"),
    ("hamiltonian", "hamiltonian"),
    ("blocks-3", "blocks-3"),
)

#: Snapshots of the objects of the helper, taken before any test uses them.
_SNAPSHOTS = {}
if BENCHMARKS:
    _SNAPSHOTS["sx-total"] = copy.deepcopy(SX_TOTAL)
    _SNAPSHOTS["hamiltonian"] = copy.deepcopy(HAMILTONIAN)
    for _name in (GIBBS_STATE,) + tuple(name for name, _ in MIXTURE_COMPONENTS):
        _SNAPSHOTS[_name] = copy.deepcopy(TEST_CASES_STATES[_name])


def _block_windows(width: int) -> SumOperator:
    """Sum of Heisenberg terms over windows of ``width`` sites, each one as a
    dense block."""
    blocks = []
    for start in range(len(SITES) - width + 1):
        operator = sum(
            SYSTEM.site_operator(label, SITES[start + k])
            * SYSTEM.site_operator(label, SITES[start + k + 1])
            for label in ("Sx", "Sy", "Sz")
            for k in range(width - 1)
        )
        blocks.append(operator.to_qutip_operator())
    return SumOperator(tuple(blocks), SYSTEM)


@functools.lru_cache(maxsize=None)
def operator(name: str):
    """The operator ``name``. A template: tests must run on a copy."""
    if name in _SNAPSHOTS:
        return _SNAPSHOTS[name]
    if name == "hamiltonian-squared":
        hamiltonian = operator("hamiltonian")
        return (hamiltonian * hamiltonian).simplify()
    return _block_windows(int(name.split("-")[1]))


@functools.lru_cache(maxsize=None)
def scalar_product(state_name: str):
    """The scalar product relative to the state. A template."""
    if state_name == "product-gibbs":
        state = _SNAPSHOTS[GIBBS_STATE]
    else:
        first, *rest = MIXTURE_COMPONENTS
        state = first[1] * _SNAPSHOTS[first[0]]
        for name, weight in rest:
            state = state + weight * _SNAPSHOTS[name]
    return fetch_covar_scalar_product(state)


if BENCHMARKS:
    FAST_CASES = [
        case(state_name, first, second)
        for state_name in STATES
        for first, second in OPERATOR_PAIRS
    ]
    GENERAL_CASES = [case(first, second) for first, second in GENERAL_PAIRS]
else:
    FAST_CASES = []
    GENERAL_CASES = []


def _evaluate(sp, op_1, op_2):
    return sp(op_1, op_2)


@pytest.mark.parametrize(["first", "second"], GENERAL_CASES)
def test_covariance_paths_agree(monkeypatch, first, second):
    """The fast kernel and the general implementation give the same value."""
    sp_fast, op_1, op_2 = (
        copy.deepcopy(scalar_product("product-gibbs")),
        copy.deepcopy(operator(first)),
        copy.deepcopy(operator(second)),
    )
    fast = sp_fast(op_1, op_2)
    monkeypatch.setattr(covar, "USE_FAST_KERNEL", False)
    sp_general = copy.deepcopy(scalar_product("product-gibbs"))
    general = sp_general(op_1, op_2)
    assert abs(fast - general) < 1e-8 * max(1.0, abs(general))


@pytest.mark.benchmark(group="bench_covariance")
@pytest.mark.parametrize(["state_name", "first", "second"], FAST_CASES)
def test_covariance_scalar_product_benchmark(benchmark, state_name, first, second):
    """Benchmark the scalar product (fast kernel)."""
    value = run_benchmark(
        benchmark,
        _evaluate,
        setup=cold(scalar_product(state_name), operator(first), operator(second)),
    )
    assert np.isfinite(value)


@pytest.mark.benchmark(group="bench_covariance")
@pytest.mark.parametrize(["first", "second"], GENERAL_CASES)
def test_covariance_general_path_benchmark(benchmark, monkeypatch, first, second):
    """Benchmark the scalar product with the general implementation."""
    monkeypatch.setattr(covar, "USE_FAST_KERNEL", False)
    value = run_benchmark(
        benchmark,
        _evaluate,
        setup=cold(scalar_product("product-gibbs"), operator(first), operator(second)),
    )
    assert np.isfinite(value)
