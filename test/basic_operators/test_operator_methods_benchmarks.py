"""Benchmarks of the interface of the operators: methods and arithmetic.

What is measured
    The cost of the methods of ``Operator`` that every other part of the
    library uses (``simplify``, ``partial_trace``, ``to_qutip`` on the sites
    where the operator acts, ...) and of ``+`` and ``*``, for the main families
    of operators.

Inputs
    Operators of ``test.helper.OPERATOR_TYPE_CASES``, over the chain of
    ``CHAIN_SIZE`` sites, and a dense block of four sites (``DENSE_BLOCK``) that
    does not depend on the size of the chain. Only the cases whose cost does not
    grow exponentially with the number of sites are here. The operators that
    are a dense block over the whole chain (``qutip operator`` of the helper),
    ``to_qutip`` of an operator that acts on sites outside the block (the
    result covers the block *and* the sites where the operator acts, so it is
    the operator of the whole system if it acts on the whole chain),
    ``norm`` or ``expm`` belong to the dense benchmarks.

How
    The operators cache their results, so each round receives a fresh copy
    (see ``cold``). The copies are made from snapshots taken here, when the
    module is imported, because the objects of ``test.helper`` are shared with
    the other tests.
"""

import copy
import operator
from test.benchmark_utils import (  # noqa: F401
    cold,
    run_benchmark,
    test_reference_benchmark,
)
from test.helper import OPERATOR_TYPE_CASES, SITES, SYSTEM

import numpy as np
import pytest
import qutip

from qalma.operators import BlockOperator

#: Families of operators (keys of ``OPERATOR_TYPE_CASES``).
HELPER_FAMILIES = (
    "local operator, hermitian",
    "One body, hermitian",
    "three body, non hermitian",
    "product operator, non hermitian",
    "sum operator, hermitian",
    "sum local qutip operators",
    "sum two-body qutip operators",
    "hermitian quadratic operator",
    "single interaction term",
)

#: A dense block of four sites. The one of the helper (``qutip operator``) acts
#: on the whole chain: its cost is exponential in ``CHAIN_SIZE``.
DENSE_BLOCK = "dense block (4 sites)"
DENSE_BLOCK_SITES = 4

FAMILIES = HELPER_FAMILIES + (DENSE_BLOCK,)

#: The families that act on at most ``DENSE_BLOCK_SITES`` sites, for which
#: ``to_qutip`` on their sites makes sense. In the others it returns the
#: operator of the whole system.
BLOCK_FAMILIES = (
    "local operator, hermitian",
    "product operator, non hermitian",
    "sum operator, hermitian",
    "sum local qutip operators",
    "sum two-body qutip operators",
    "single interaction term",
    DENSE_BLOCK,
)

_MISSING = [name for name in HELPER_FAMILIES if name not in OPERATOR_TYPE_CASES]
if _MISSING:
    raise KeyError(f"The families {_MISSING} are not in OPERATOR_TYPE_CASES.")


def _dense_block():
    """A random hermitian block over the first sites of the chain."""
    rng = np.random.default_rng(20261201)
    dim = 2**DENSE_BLOCK_SITES
    matrix = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    qobj = qutip.Qobj(matrix + matrix.conj().T, dims=[[2] * DENSE_BLOCK_SITES] * 2)
    names = {site: pos for pos, site in enumerate(SITES[:DENSE_BLOCK_SITES])}
    return BlockOperator(qobj, names=names, system=SYSTEM)


#: Snapshots of the operators, taken before any test uses them.
TEMPLATES = {name: copy.deepcopy(OPERATOR_TYPE_CASES[name]) for name in HELPER_FAMILIES}
TEMPLATES[DENSE_BLOCK] = _dense_block()

#: Two sites, for the methods that act on a part of the system.
PAIR = tuple(SITES[:2])

#: The methods to measure: name -> function of the operator.
METHODS = {
    "simplify": lambda op: op.simplify(),
    "flat": lambda op: op.flat(),
    "as_sum_of_products": lambda op: op.as_sum_of_products(),
    "hermitian_part": lambda op: op.hermitian_part(),
    "tidyup": lambda op: op.tidyup(),
    "partial_trace": lambda op: op.partial_trace(frozenset(PAIR)),
    "reduce": lambda op: op.reduce(frozenset(PAIR)),
    "tr": lambda op: op.tr(),
    "dag": lambda op: op.dag(),
    "to_qutip_block": lambda op: op.to_qutip(tuple(sorted(op.acts_over()))),
}

#: Combinations that repeat the cost of ``simplify``: a quadratic form is
#: converted to a sum of products, which is expensive, in all of them.
REPEATED = {
    ("flat", "hermitian quadratic operator"),
    ("as_sum_of_products", "hermitian quadratic operator"),
    ("reduce", "hermitian quadratic operator"),
}

#: Combinations that take less than 3 microseconds (the method returns the
#: operator itself, or does almost nothing). A single call, on a cold object,
#: cannot be measured at that scale: the result is noise, which would only
#: produce false regressions. Measured at ``CHAIN_SIZE=10``; they do not
#: depend on the size of the chain.
CONSTANT_TIME = {
    ("as_sum_of_products", "One body, hermitian"),
    ("as_sum_of_products", "local operator, hermitian"),
    ("as_sum_of_products", "product operator, non hermitian"),
    ("as_sum_of_products", "sum operator, hermitian"),
    ("as_sum_of_products", "sum two-body qutip operators"),
    ("as_sum_of_products", "three body, non hermitian"),
    ("dag", "One body, hermitian"),
    ("dag", "local operator, hermitian"),
    ("dag", "sum local qutip operators"),
    ("dag", "sum operator, hermitian"),
    ("dag", "sum two-body qutip operators"),
    ("flat", "One body, hermitian"),
    ("flat", "local operator, hermitian"),
    ("flat", "product operator, non hermitian"),
    ("flat", "sum local qutip operators"),
    ("flat", "sum operator, hermitian"),
    ("flat", "sum two-body qutip operators"),
    ("hermitian_part", "One body, hermitian"),
    ("hermitian_part", "hermitian quadratic operator"),
    ("hermitian_part", "local operator, hermitian"),
    ("hermitian_part", "single interaction term"),
    ("hermitian_part", "sum local qutip operators"),
    ("hermitian_part", "sum operator, hermitian"),
    ("hermitian_part", "sum two-body qutip operators"),
    ("reduce", "local operator, hermitian"),
    ("reduce", "product operator, non hermitian"),
    ("reduce", "sum local qutip operators"),
    ("simplify", "One body, hermitian"),
    ("simplify", "local operator, hermitian"),
    ("tidyup", "hermitian quadratic operator"),
    ("tidyup", "single interaction term"),
    ("tidyup", "sum local qutip operators"),
    ("tr", "sum local qutip operators"),
    ("dag", "dense block (4 sites)"),
    ("flat", "dense block (4 sites)"),
    ("hermitian_part", "dense block (4 sites)"),
    ("simplify", "dense block (4 sites)"),
}

METHOD_CASES = [
    pytest.param(method, family, id=f"{method}-{family}")
    for method in METHODS
    for family in FAMILIES
    if (method, family) not in REPEATED | CONSTANT_TIME
    and (method != "to_qutip_block" or family in BLOCK_FAMILIES)
]

#: The binary operations.
OPERATIONS = {"add": operator.add, "mul": operator.mul}

#: Pairs of families to operate.
OPERAND_PAIRS = (
    ("sum operator, hermitian", "sum operator, hermitian"),
    ("One body, hermitian", "One body, hermitian"),
    ("three body, non hermitian", "sum operator, hermitian"),
    ("product operator, non hermitian", "sum operator, hermitian"),
    ("sum local qutip operators", "sum operator, hermitian"),
    ("sum two-body qutip operators", "sum two-body qutip operators"),
    (DENSE_BLOCK, DENSE_BLOCK),
    ("hermitian quadratic operator", "hermitian quadratic operator"),
)

ARITHMETIC_CASES = [
    pytest.param(name, left, right, id=f"{name}-{left}-{right}")
    for name in OPERATIONS
    for left, right in OPERAND_PAIRS
]


@pytest.mark.benchmark(group="bench_operators")
@pytest.mark.parametrize(["method", "family"], METHOD_CASES)
def test_operator_method_benchmark(benchmark, method, family):
    """Benchmark a method of ``Operator`` on a fresh operator."""
    run_benchmark(benchmark, METHODS[method], setup=cold(TEMPLATES[family]))


@pytest.mark.benchmark(group="bench_operators")
@pytest.mark.parametrize(["name", "left", "right"], ARITHMETIC_CASES)
def test_operator_arithmetic_benchmark(benchmark, name, left, right):
    """Benchmark ``left + right`` or ``left * right`` on fresh operators."""
    run_benchmark(
        benchmark,
        OPERATIONS[name],
        setup=cold(TEMPLATES[left], TEMPLATES[right]),
    )


def test_block_families_act_on_few_sites():
    """The families that are converted to qutip act on few sites.

    It is not a benchmark: it checks the assumption of ``BLOCK_FAMILIES``, that
    would otherwise make ``to_qutip_block`` time the conversion of the whole
    system, which is exponential in the size of the chain.
    """
    for name in BLOCK_FAMILIES:
        support = copy.deepcopy(TEMPLATES[name]).acts_over()
        assert support is not None and len(support) <= DENSE_BLOCK_SITES, name
