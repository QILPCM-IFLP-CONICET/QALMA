"""Benchmarks of the iterated commutators and of the fidelity.

What is measured
    ``commutator`` applied repeatedly, ``[op1, [op1, ... op2]]``, and
    ``fidelity`` between two product states.

Inputs
    Three pairs of operators of ``test.helper`` and several numbers of nested
    commutators. ``[H + Sz_Total, Sz_Total]`` is zero, so a single depth is
    measured: the others repeat the first commutator on zero
    (``test_commutators_do_not_vanish`` checks that the other cases do not).
    For the fidelity, all the pairs of product states of
    ``test.helper.TEST_CASES_STATES``.

How
    The operators and the states cache their results, so each round receives
    copies (see ``cold``). The copies are made from snapshots taken when the
    module is imported, because the objects of ``test.helper`` are shared with
    the other tests.
"""

import copy
from test.benchmark_utils import (  # noqa: F401
    BENCHMARKS,
    case,
    cold,
    run_benchmark,
    test_reference_benchmark,
)
from test.helper import HAMILTONIAN, SX_A, SX_TOTAL, SZ_TOTAL, TEST_CASES_STATES

import pytest

from qalma.operators import ProductOperator
from qalma.operators.functions import commutator, fidelity

#: Operands: ``label -> (op1, op2)``. The benchmarks compute
#: ``[op1, [op1, ... op2]]``.
COMMUTATOR_OPERANDS = {
    "[H+Sz_Total, Sx_Total]": (HAMILTONIAN + SZ_TOTAL, SX_TOTAL),
    "[H+Sz_Total, Sz_Total]": (HAMILTONIAN + SZ_TOTAL, SZ_TOTAL),
    "[H, SX_A]": (HAMILTONIAN, SX_A),
}

#: Numbers of nested commutators of each pair of operands.
COMMUTATOR_DEPTHS = {
    "[H+Sz_Total, Sx_Total]": (2, 6, 8),
    "[H+Sz_Total, Sz_Total]": (2,),
    "[H, SX_A]": (2, 6, 8),
}

#: Snapshots of the operands and of the states, taken before any test uses
#: them.
_OPERANDS = {}
_STATES = {}

#: Names of the product states of the helper.
PRODUCT_STATES = tuple(
    name for name, rho in TEST_CASES_STATES.items() if isinstance(rho, ProductOperator)
)

if BENCHMARKS:
    _OPERANDS.update(copy.deepcopy(COMMUTATOR_OPERANDS))
    _STATES.update(
        {name: copy.deepcopy(TEST_CASES_STATES[name]) for name in PRODUCT_STATES}
    )
    COMMUTATOR_CASES = [
        case(label, deep)
        for label, depths in COMMUTATOR_DEPTHS.items()
        for deep in depths
    ]
    FIDELITY_CASES = [
        case(name_rho, name_sigma)
        for name_rho in PRODUCT_STATES
        for name_sigma in PRODUCT_STATES
    ]
else:
    COMMUTATOR_CASES = []
    FIDELITY_CASES = []


def _nested_commutator(op1, op2, deep):
    """``[op1, [op1, ... op2]]`` with ``deep`` commutators."""
    result = op2
    for _ in range(deep):
        result = commutator(op1, result)
    return result


@pytest.mark.parametrize(["label", "deep"], COMMUTATOR_CASES)
def test_commutators_do_not_vanish(label, deep):
    """The last commutator of a case acts on something that is not zero, unless
    it is the first one of its operands (which is what the case measures)."""
    op1, op2 = copy.deepcopy(_OPERANDS[label])
    if deep > min(COMMUTATOR_DEPTHS[label]):
        assert _nested_commutator(op1, op2, deep - 1)


@pytest.mark.parametrize(["label", "deep"], COMMUTATOR_CASES)
def test_iterated_commutator_benchmark(benchmark, label, deep):
    """Benchmark the iterated commutators."""
    op1, op2 = _OPERANDS[label]
    run_benchmark(
        benchmark,
        lambda op1, op2: _nested_commutator(op1, op2, deep),
        setup=cold(op1, op2),
    )


@pytest.mark.parametrize(["name_rho", "name_sigma"], FIDELITY_CASES)
def test_fidelity_benchmark(benchmark, name_rho, name_sigma):
    """Benchmark the fidelity between two product states."""
    fidelity1 = run_benchmark(
        benchmark,
        lambda rho, sigma: fidelity(rho, sigma),
        setup=cold(_STATES[name_rho], _STATES[name_sigma]),
    )
    assert 0 <= fidelity1 <= 1.000000000001
