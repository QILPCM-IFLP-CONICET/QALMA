"""Benchmarks of the projections onto n-body operators.

What is measured
    The cost of ``project_to_n_body_operator`` and ``project_operator_to_n_body``
    over sums of operators, and of the functions that project a single term
    onto the one-body (``_project_*_to_one_body``) and the n-body
    (``_project_*_combinatorial`` and ``_project_*_recursive``) operators, for
    product operators and for operators that are dense blocks.

Inputs
    Terms (``product_<i>``: product of ``i+1`` factors; ``*_qutip``: the same
    as a dense block; ``complex_<m>``: a dense block over ``m`` sites), five
    operators (squared and simplified), and eight reference states. All the
    names are known without building anything. The terms and the operators are
    built the first time that a test needs them, so collecting the tests is
    cheap and a run of a subset only builds what it uses. The cases where
    ``nbody`` is not smaller than the number of sites of the term are not
    generated: the projection returns the operator untouched.

How
    The operators and the states cache their results (``simplify``,
    ``partial_trace``, ``to_qutip``, ...), so each round receives a fresh copy
    (see ``cold``). The templates are not shared with other tests: the terms and
    the operators are built here, and the states are snapshots taken when the
    module is imported.
"""

import copy
import functools
import re
from test.benchmark_utils import (  # noqa: F401
    BENCHMARKS,
    case,
    cold,
    run_benchmark,
    test_reference_benchmark,
)
from test.helper import (
    CHAIN_SIZE,
    HAMILTONIAN,
    SITES,
    SX_A,
    SX_B,
    SX_TOTAL,
    SYSTEM,
    SZ_C,
    TEST_CASES_STATES,
)
from typing import Callable, Dict, Optional

import pytest

from qalma.operators import Operator, ProductOperator
from qalma.operators.states.gibbs import GibbsProductDensityOperator
from qalma.projections import (
    project_operator_to_n_body,
)
from qalma.projections.nbody import (  # Product; Qutip; One body
    _project_product_operator_combinatorial,
    _project_product_operator_recursive,
    _project_product_operator_to_one_body,
    _project_qutip_operator_combinatorial,
    _project_qutip_operator_recursive,
    _project_qutip_operator_to_one_body,
    project_to_n_body_operator,
)

# Names of the cases. They are known without building any object.

#: Terms that are products of ``i + 1`` factors (``ProductOperator``).
PRODUCT_TERMS = tuple(f"product_{i}" for i in range(min(8, len(SITES))))
#: Terms that are dense blocks (the products as blocks, and ``complex_<m>``,
#: a sum of two-body Heisenberg terms over ``m`` sites).
QUTIP_TERMS = tuple(f"{name}_qutip" for name in PRODUCT_TERMS) + tuple(
    f"complex_{m}" for m in range(2, min(8, len(SITES) + 1))
)

STATE_NAMES = (
    "None",
    "fully mixed",
    "z semipolarized",
    "x semipolarized",
    "first full polarized",
    "gibbs_sz",
    "gibbs_sz_as_product",
    "gibbs_sz_bar",
)

#: The operators to project: name -> function that builds the operator.
OPERATOR_BUILDERS: Dict[str, Callable[[], Operator]] = {
    "sx_total": lambda: SX_TOTAL,
    "-sx_total - sx_total^2/(N-1)": lambda: (
        -SX_TOTAL - SX_TOTAL * SX_TOTAL / (CHAIN_SIZE - 1)
    ),
    "sx_A*sx_B": lambda: SX_A * SX_B,
    "Hamiltonian": lambda: HAMILTONIAN,
    "sx_A*sx_B*sz_C+ sx_A * sx_B": lambda: SX_A * SX_B * SZ_C + SX_A * SX_B,
}

_MISSING = [name for name in STATE_NAMES[1:] if name not in TEST_CASES_STATES]
if _MISSING:
    raise KeyError(f"The states {_MISSING} are not in TEST_CASES_STATES.")


def n_sites(name: str) -> int:
    """Number of sites on which the term ``name`` acts."""
    kind, number = re.match(r"(product|complex)_(\d+)", name).groups()
    return int(number) + (1 if kind == "product" else 0)


def is_trivial_projection(name: str, nbody: int) -> bool:
    """True if projecting the term onto ``nbody``-body operators returns it
    untouched, because it acts on no more than ``nbody`` sites. Such cases
    measure only the early return, so they are not benchmarked.
    """
    return nbody >= n_sites(name)


@functools.lru_cache(maxsize=None)
def term(name: str) -> Operator:
    """The term ``name``, built the first time it is requested.

    The result is a template: tests must not run on it, but on a copy.
    """
    base = name.removesuffix("_qutip")
    kind, number = re.match(r"(product|complex)_(\d+)", base).groups()
    if kind == "product":
        operator = ProductOperator(
            {SITES[k]: SX_A.operator for k in range(int(number) + 1)}, 1, SYSTEM
        )
    else:
        operator = sum(
            sum(
                SYSTEM.site_operator(op_name, SITES[k])
                * SYSTEM.site_operator(op_name, SITES[k + 1])
                for op_name in ["Sx", "Sy", "Sz"]
            )
            for k in range(int(number) - 1)
        )
    if kind == "complex" or name.endswith("_qutip"):
        return operator.to_qutip_operator()
    return operator


@functools.lru_cache(maxsize=None)
def operator_squared(name: str) -> Operator:
    """The square of the operator ``name``, simplified. A template."""
    operator = OPERATOR_BUILDERS[name]()
    return (operator * operator).simplify()


def ensure_product_state(state):
    if isinstance(state, GibbsProductDensityOperator):
        return state.to_product_state()
    return state


#: Snapshots of the reference states (cheap), taken before any test uses them.
TEST_STATES: Dict[str, Optional[Operator]] = {"None": None}
if BENCHMARKS:
    TEST_STATES.update(
        {
            name: copy.deepcopy(ensure_product_state(TEST_CASES_STATES[name]))
            for name in STATE_NAMES[1:]
        }
    )


if BENCHMARKS:
    ONE_BODY_PRODUCT_CASES = [
        case(name, state_name)
        for name in PRODUCT_TERMS
        for state_name in STATE_NAMES
        if not is_trivial_projection(name, 1)
    ]
    ONE_BODY_QUTIP_CASES = [
        case(name, state_name)
        for name in QUTIP_TERMS
        for state_name in STATE_NAMES
        if not is_trivial_projection(name, 1)
    ]
    PRODUCT_PROJECTOR_CASES = [
        case(name, state_name, projector, nbody)
        for name in PRODUCT_TERMS
        for state_name in STATE_NAMES
        for projector in (
            "_project_product_operator_to_n_body_recursive",
            "_project_product_operator_combinatorial",
        )
        for nbody in range(8)
        if not is_trivial_projection(name, nbody)
    ]
    QUTIP_PROJECTOR_CASES = [
        case(name, state_name, projector, nbody)
        for name in QUTIP_TERMS
        for state_name in STATE_NAMES
        for projector in (
            "_project_qutip_operator_recursive",
            "_project_qutip_operator_combinatorial",
        )
        for nbody in range(8)
        if not is_trivial_projection(name, nbody)
    ]
    NBODY_CASES = [
        case(name, proj_name, state_name, nbody)
        for nbody in range(4)
        for name in OPERATOR_BUILDERS
        for state_name in STATE_NAMES
        for proj_name in ("project_to_n_body_operator", "project_operator_to_n_body")
    ]
else:
    ONE_BODY_PRODUCT_CASES = []
    ONE_BODY_QUTIP_CASES = []
    PRODUCT_PROJECTOR_CASES = []
    QUTIP_PROJECTOR_CASES = []
    NBODY_CASES = []


@pytest.mark.parametrize("name", PRODUCT_TERMS + QUTIP_TERMS if BENCHMARKS else [])
def test_term_sites_match_name(name):
    """The number of sites that the names of the terms promise is the real one."""
    operator = term(name)
    acts_over = operator.acts_over()
    assert len(acts_over) == n_sites(name)
    assert hasattr(operator, "site_factors") == (name in PRODUCT_TERMS)


@pytest.mark.benchmark(group="bench_projector")
@pytest.mark.parametrize(["name", "state_name"], ONE_BODY_PRODUCT_CASES)
def test_one_body_product_projector_benchmark(benchmark, name, state_name):
    state = TEST_STATES[state_name]
    run_benchmark(
        benchmark,
        lambda operator, sigma: _project_product_operator_to_one_body(operator, sigma),
        setup=cold(term(name), state),
    )


@pytest.mark.benchmark(group="bench_projector")
@pytest.mark.parametrize(["name", "state_name"], ONE_BODY_QUTIP_CASES)
def test_one_body_qutip_projector_benchmark(benchmark, name, state_name):
    state = TEST_STATES[state_name]
    run_benchmark(
        benchmark,
        lambda operator, sigma: _project_qutip_operator_to_one_body(operator, sigma),
        setup=cold(term(name), state),
    )


PRODUCT_PROJECTORS = {
    "_project_product_operator_to_n_body_recursive": (
        _project_product_operator_recursive
    ),
    "_project_product_operator_combinatorial": _project_product_operator_combinatorial,
}

QUTIP_PROJECTORS = {
    "_project_qutip_operator_recursive": _project_qutip_operator_recursive,
    "_project_qutip_operator_combinatorial": _project_qutip_operator_combinatorial,
}


@pytest.mark.benchmark(group="bench_projector")
@pytest.mark.parametrize(
    ["name", "state_name", "projector", "nbody"], PRODUCT_PROJECTOR_CASES
)
def test_product_projectors_benchmark(benchmark, name, state_name, projector, nbody):
    function = PRODUCT_PROJECTORS[projector]
    state = TEST_STATES[state_name]
    run_benchmark(
        benchmark,
        lambda operator, sigma: function(operator, nbody, sigma),
        setup=cold(term(name), state),
    )


@pytest.mark.benchmark(group="bench_projector")
@pytest.mark.parametrize(
    ["name", "state_name", "projector", "nbody"], QUTIP_PROJECTOR_CASES
)
def test_qutip_projectors_benchmark(benchmark, name, state_name, projector, nbody):
    function = QUTIP_PROJECTORS[projector]
    state = TEST_STATES[state_name]
    run_benchmark(
        benchmark,
        lambda operator, sigma: function(operator, nbody, sigma),
        setup=cold(term(name), state),
    )


#: The functions that project an operator onto the n-body operators.
PROJECTION_FUNCTIONS = {
    "project_to_n_body_operator": project_to_n_body_operator,
    "project_operator_to_n_body": project_operator_to_n_body,
}


@pytest.mark.benchmark(group="bench_projector")
@pytest.mark.parametrize(
    ["op_name", "projection_name", "state_name", "nbody"], NBODY_CASES
)
def test_nbody_projection_benchmark(
    benchmark, op_name, projection_name, state_name, nbody
):
    """Test the mean field projection over different states, and using both
    implementations.
    """
    projection_function = PROJECTION_FUNCTIONS[projection_name]
    sigma0 = TEST_STATES[state_name]
    op_sq = operator_squared(op_name)

    result = run_benchmark(
        benchmark,
        lambda operator, sigma: projection_function(operator, nbody, sigma),
        setup=cold(op_sq, sigma0),
    )

    if sigma0 is None:
        eval_orig, eval_proj = (
            op_sq.tr(),
            result.tr(),
        )
    else:
        eval_orig, eval_proj = sigma0.expect([op_sq, result])

    assert abs(eval_orig - eval_proj) < 2.0e-6
