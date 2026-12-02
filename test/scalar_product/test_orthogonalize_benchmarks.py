"""Benchmarks of the orthogonalization of bases of operators.

What is measured
    The cost of ``orthogonalize_basis_gs`` (the default method),
    ``orthogonalize_basis_cholesky``, ``orthogonalize_basis_svd``,
    ``build_hermitian_basis`` and ``operator_components``, with the scalar
    products that the library uses (covariance over a product Gibbs state, and
    Hilbert-Schmidt).

Inputs
    Two bases of operators of the spin chain: the local operators ``Sx, Sy,
    Sz`` of all the sites (``3 * CHAIN_SIZE`` operators), and the two-body
    products of them between nearest neighbours of the first
    ``TWO_BODY_SITES`` sites (``9 * (TWO_BODY_SITES - 1)`` operators). The
    second one does not grow with the chain: the cost of the orthogonalization
    grows as the cube of the number of operators, and with the whole chain
    the symmetric method (SVD) would not fit in a benchmark. The bases are built
    the first time that a test uses them. ``operator_components`` projects the
    Hamiltonian over the orthonormal basis of the local operators.
    ``orthogonalize_basis`` is not measured: it calls
    ``orthogonalize_basis_gs``.

How
    The scalar products and the operators cache their results, so each round
    receives copies (see ``cold``). The state of the covariance and the Hamiltonian are
    snapshots taken when the module is imported, because the states of ``test.helper``
    are shared with the other tests.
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
from test.helper import HAMILTONIAN, SITES, SYSTEM, TEST_CASES_STATES

import pytest

from qalma.scalarprod import (
    build_hermitian_basis,
    fetch_covar_scalar_product,
    fetch_hs_scalar_product,
    operator_components,
)
from qalma.scalarprod.orthogonalize import (
    orthogonalize_basis_cholesky,
    orthogonalize_basis_gs,
    orthogonalize_basis_svd,
)

#: Sites of the two-body basis (fixed, see the docstring of the module).
TWO_BODY_SITES = 6

COVARIANCE_STATE = "ProductGibbs from One body, hermitian"

#: Names of the scalar products and of the bases.
SCALAR_PRODUCTS = ("covariance", "hilbert-schmidt")
BASES = ("local", "two-body")

#: The orthogonalization methods.
ORTHOGONALIZERS = {
    "gram-schmidt": orthogonalize_basis_gs,
    "cholesky": orthogonalize_basis_cholesky,
    "svd": orthogonalize_basis_svd,
}

_SPIN_OPERATORS = ("Sx", "Sy", "Sz")

#: Snapshots of the state and of the Hamiltonian, taken before any test uses them.
_STATE = []
_HAMILTONIAN = []
if BENCHMARKS:
    _STATE.append(copy.deepcopy(TEST_CASES_STATES[COVARIANCE_STATE]))
    _HAMILTONIAN.append(copy.deepcopy(HAMILTONIAN))


@functools.lru_cache(maxsize=None)
def scalar_product(name: str):
    """The scalar product ``name``. A template: tests must run on a copy."""
    if name == "covariance":
        return fetch_covar_scalar_product(_STATE[0])
    return fetch_hs_scalar_product()


@functools.lru_cache(maxsize=None)
def basis(name: str) -> tuple:
    """The basis ``name``, a tuple of operators. A template."""
    if name == "local":
        return tuple(
            SYSTEM.site_operator(label, site)
            for site in SITES
            for label in _SPIN_OPERATORS
        )
    sites = SITES[:TWO_BODY_SITES]
    return tuple(
        SYSTEM.site_operator(label_1, site_1) * SYSTEM.site_operator(label_2, site_2)
        for site_1, site_2 in zip(sites[:-1], sites[1:])
        for label_1 in _SPIN_OPERATORS
        for label_2 in _SPIN_OPERATORS
    )


@functools.lru_cache(maxsize=None)
def orthonormal_local_basis(sp_name: str) -> tuple:
    """The orthonormal basis of the local operators, for ``operator_components``."""
    return tuple(orthogonalize_basis_gs(list(basis("local")), scalar_product(sp_name)))


if BENCHMARKS:
    ORTHOGONALIZE_CASES = [
        case(method, basis_name, sp_name)
        for method in ORTHOGONALIZERS
        for basis_name in BASES
        for sp_name in SCALAR_PRODUCTS
    ]
    HERMITIAN_CASES = [
        case(basis_name, sp_name) for basis_name in BASES for sp_name in SCALAR_PRODUCTS
    ]
    COMPONENTS_CASES = [case(sp_name) for sp_name in SCALAR_PRODUCTS]
else:
    ORTHOGONALIZE_CASES = []
    HERMITIAN_CASES = []
    COMPONENTS_CASES = []


@pytest.mark.benchmark(group="bench_orthogonalize")
@pytest.mark.parametrize(["method", "basis_name", "sp_name"], ORTHOGONALIZE_CASES)
def test_orthogonalize_basis_benchmark(benchmark, method, basis_name, sp_name):
    function = ORTHOGONALIZERS[method]
    run_benchmark(
        benchmark,
        lambda ops, sp: function(list(ops), sp),
        setup=cold(basis(basis_name), scalar_product(sp_name)),
    )


@pytest.mark.benchmark(group="bench_orthogonalize")
@pytest.mark.parametrize(["basis_name", "sp_name"], HERMITIAN_CASES)
def test_build_hermitian_basis_benchmark(benchmark, basis_name, sp_name):
    run_benchmark(
        benchmark,
        lambda ops, sp: build_hermitian_basis(list(ops), sp),
        setup=cold(basis(basis_name), scalar_product(sp_name)),
    )


@pytest.mark.benchmark(group="bench_orthogonalize")
@pytest.mark.parametrize("sp_name", COMPONENTS_CASES)
def test_operator_components_benchmark(benchmark, sp_name):
    run_benchmark(
        benchmark,
        lambda op, ortho, sp: operator_components(op, list(ortho), sp),
        setup=cold(
            _HAMILTONIAN[0],
            orthonormal_local_basis(sp_name),
            scalar_product(sp_name),
        ),
    )
