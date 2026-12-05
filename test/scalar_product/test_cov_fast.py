"""Tests for the fast covariance-product kernel relative to product states."""

import copy
import gc
import itertools
import types

import numpy as np
import pytest
import qutip

from qalma import build_system
from qalma.operators import BlockOperator, ProductOperator
from qalma.operators.states import GibbsProductDensityOperator
from qalma.scalarprod import _cov_fast, covar, fetch_covar_scalar_product

SIZE = 5


@pytest.fixture(scope="module")
def chain():
    """Spin chain, its sites, and a few building blocks."""
    system = build_system("open chain lattice", "spin", L=SIZE, J=1.0)
    sites = tuple(system.sites)
    ops = {
        name: [system.site_operator(f"{name}@{site}") for site in sites]
        for name in ("Sx", "Sy", "Sz", "Splus", "Sminus")
    }
    ham = system.global_operator("Hamiltonian")
    return system, sites, ops, ham


def random_product_state(system, sites, ops, seed):
    """A product state with random, non-diagonal local states."""
    rng = np.random.default_rng(seed)
    kappa = sum(
        rng.normal() * ops["Sx"][i]
        + rng.normal() * ops["Sy"][i]
        + rng.normal() * ops["Sz"][i]
        for i in range(len(sites))
    )
    return GibbsProductDensityOperator(kappa.simplify()).to_product_state()


def operator_cases(system, sites, ops, ham):
    """Operators with local, product, dense, scalar and non-Hermitian terms."""
    sx, sz, sp_, sm = ops["Sx"], ops["Sz"], ops["Splus"], ops["Sminus"]
    return {
        "local": 0.3 * sx[0] + 0.7 * sz[3],
        "hamiltonian": ham.simplify(),
        "ham_times_local": (ham * sx[1]).simplify(),
        "products_unsimplified": sx[0] * sz[1] + 2.0 * sz[2] * sx[4],
        "non_hermitian_products": sp_[1] * sz[2] + 0.5j * sm[3],
        "with_scalar": (ham + 1.5).simplify(),
        "three_body": (sx[0] * sz[1] * sx[2] + sz[2] * sz[3] * sz[4]).simplify(),
        "ham_squared": (ham * ham).simplify(),
        "dense_block": BlockOperator(
            qutip.Qobj(
                np.random.default_rng(3).normal(size=(8, 8))
                + 1j * np.random.default_rng(4).normal(size=(8, 8)),
                dims=[[2, 2, 2], [2, 2, 2]],
            ),
            system,
            names={sites[1]: 0, sites[3]: 1, sites[2]: 2},
        ),
    }


def exact_cov(rho, op_1, op_2, sites):
    """<{op_1^dagger, op_2}>/2 with dense matrices."""
    r = rho.to_qutip(sites)
    a = op_1.to_qutip(sites)
    b = op_2.to_qutip(sites)
    return 0.5 * (r * (a.dag() * b + b * a.dag())).tr()


@pytest.fixture(scope="module")
def cases(chain):
    """Reference state and operator cases."""
    system, sites, ops, ham = chain
    rho = random_product_state(system, sites, ops, seed=7)
    return rho, operator_cases(system, sites, ops, ham)


@pytest.mark.parametrize(
    "name_1",
    [
        "local",
        "hamiltonian",
        "ham_times_local",
        "products_unsimplified",
        "non_hermitian_products",
        "with_scalar",
        "three_body",
        "ham_squared",
        "dense_block",
    ],
)
@pytest.mark.parametrize(
    "name_2",
    [
        "local",
        "hamiltonian",
        "products_unsimplified",
        "non_hermitian_products",
        "three_body",
        "dense_block",
    ],
)
def test_scalar_product_matches_dense(chain, cases, name_1, name_2):
    """The covariance product agrees with the dense computation."""
    _, sites, _, _ = chain
    rho, ops = cases
    sp = fetch_covar_scalar_product(rho)
    op_1, op_2 = ops[name_1], ops[name_2]
    value = sp(op_1, op_2)
    expected = exact_cov(rho, op_1, op_2, sites)
    if op_1.isherm and op_2.isherm:
        expected = np.real(expected)
    assert value == pytest.approx(expected, abs=1e-10)


@pytest.mark.parametrize(
    "name",
    [
        "local",
        "hamiltonian",
        "non_hermitian_products",
        "three_body",
        "ham_squared",
        "dense_block",
    ],
)
def test_norm_matches_dense(chain, cases, name):
    """||A||^2 = <{A^dagger, A}>/2, also for operators with non-normal terms.

    Regression: the general implementation used <T^dagger T> for the diagonal
    contributions, which is wrong for non-normal terms.
    """
    _, sites, _, _ = chain
    rho, ops = cases
    sp = fetch_covar_scalar_product(rho)
    op = ops[name]
    assert sp(op, op) == pytest.approx(
        np.real(exact_cov(rho, op, op, sites)), abs=1e-10
    )


def test_fast_kernel_used_for_supported_terms(chain, cases):
    """All the terms of the cases are supported by the fast kernel."""
    rho, ops = cases
    for name, op in ops.items():
        flat = op.simplify().flat()
        assert _cov_fast.fast_cov_prod_sp(rho, flat, flat, op.isherm) is not None, name


def test_fallback_for_unsupported_terms(chain, cases, monkeypatch):
    """Dense terms larger than MAX_DENSE_SITES use the general implementation."""
    _, sites, _, _ = chain
    rho, ops = cases
    op = ops["hamiltonian"]  # dense two-site terms after simplify
    flat = op.simplify().flat()
    monkeypatch.setattr(_cov_fast, "MAX_DENSE_SITES", 1)
    assert _cov_fast.fast_cov_prod_sp(rho, flat, flat, True) is None
    sp = fetch_covar_scalar_product(rho)
    assert sp(op, ops["local"]) == pytest.approx(
        np.real(exact_cov(rho, op, ops["local"], sites)), abs=1e-8
    )


def test_switch_off_fast_kernel(chain, cases, monkeypatch):
    """With USE_FAST_KERNEL=False, Hermitian products agree with the fast kernel."""
    rho, ops = cases
    sp = fetch_covar_scalar_product(rho)
    pairs = [("hamiltonian", "ham_times_local"), ("three_body", "local")]
    fast = [sp(ops[a], ops[b]) for a, b in pairs]
    monkeypatch.setattr(covar, "USE_FAST_KERNEL", False)
    general = [sp(ops[a], ops[b]) for a, b in pairs]
    assert np.allclose(fast, general, atol=1e-8)


def test_gram_matrix_matches_dense(chain, cases):
    """compute_gram_matrix uses the fast kernel and agrees with dense matrices."""
    _, sites, _, _ = chain
    rho, ops = cases
    basis = tuple(
        ops[name] for name in ("local", "hamiltonian", "three_body", "with_scalar")
    )
    gram = fetch_covar_scalar_product(rho).compute_gram_matrix(basis)
    expected = np.array(
        [[np.real(exact_cov(rho, a, b, sites)) for b in basis] for a in basis]
    )
    assert np.allclose(gram, expected, atol=1e-10)


def test_cache_survives_temporary_operators(chain):
    """Reusing the cache with short-lived operators never mixes their data."""
    system, sites, ops, ham = chain
    rho = random_product_state(system, sites, ops, seed=11)
    sp = fetch_covar_scalar_product(rho)
    rng = np.random.default_rng(5)
    for _ in range(20):
        coeffs = rng.normal(size=3)
        i, j = rng.choice(SIZE, size=2, replace=False)
        op = (
            coeffs[0] * ops["Sx"][i] * ops["Sz"][j]
            + coeffs[1] * ops["Sy"][j]
            + coeffs[2] * ham
        ).simplify()
        assert sp(op, op) == pytest.approx(
            np.real(exact_cov(rho, op, op, sites)), abs=1e-10
        )
        del op
        gc.collect()


def test_cache_bound_to_state(chain, cases):
    """A cache built for another state is not used."""
    system, sites, ops, ham = chain
    rho, cases_ops = cases
    other = random_product_state(system, sites, ops, seed=99)
    cache = _cov_fast.DenseTermCache(other)
    op = cases_ops["hamiltonian"].simplify().flat()
    value = _cov_fast.fast_cov_prod_sp(rho, op, op, True, cache)
    assert value == pytest.approx(np.real(exact_cov(rho, op, op, sites)), abs=1e-10)


def test_product_terms_are_not_densified(chain):
    """Pairs of product terms are evaluated site by site."""
    system, sites, ops, ham = chain
    rho = random_product_state(system, sites, ops, seed=2)
    long_product = (
        ops["Sx"][0] * ops["Sz"][1] * ops["Sx"][2] * ops["Sz"][3] * ops["Sx"][4]
    )
    assert isinstance(long_product, ProductOperator)
    cache = _cov_fast.DenseTermCache(rho)
    value = _cov_fast.fast_cov_prod_sp(rho, long_product, long_product, True, cache)
    assert value == pytest.approx(
        np.real(exact_cov(rho, long_product, long_product, sites)), abs=1e-12
    )
    assert not cache._reduced  # no reduction to dense matrices was needed


def test_local_states_read_without_qutip_conversion(chain, monkeypatch):
    """``sigma`` reads the dense factors; it does not build their ``Qobj``."""
    system, sites, ops, ham = chain
    state = random_product_state(system, sites, ops, seed=7)
    expected = {
        site: np.asarray(factor.full())
        for site, factor in state.site_factors_qutip.items()
    }
    fresh = copy.deepcopy(state)
    fresh.__dict__.pop("site_factors_qutip", None)

    def fail(self):
        raise AssertionError("site_factors_qutip must not be used")

    monkeypatch.setattr(type(fresh), "site_factors_qutip", property(fail))
    cache = _cov_fast.DenseTermCache(fresh)
    for site in sites:
        assert np.allclose(cache.sigma(site), expected[site], atol=1e-14)


def _cache_nbytes(cache):
    """Bytes of the arrays of the cache, computed from its content."""
    total = sum(
        _cov_fast._representation_nbytes(rep) for _, rep in cache._terms.values()
    )
    arrays = (*cache._reduced.values(), *cache._left.values(), *cache._right.values())
    return total + sum(array.nbytes for array in arrays)


def test_cache_counts_its_bytes(chain, cases):
    """``nbytes`` is the size of the arrays that the cache holds."""
    system, sites, ops, ham = chain
    rho, cases_ops = cases
    cache = _cov_fast.DenseTermCache(rho)
    assert cache.nbytes == 0
    for name in ("hamiltonian", "dense_block", "three_body"):
        op = cases_ops[name].simplify().flat()
        _cov_fast.fast_cov_prod_sp(rho, op, op, True, cache)
    assert cache.nbytes > 0
    assert cache.nbytes == _cache_nbytes(cache)
    cache.clear()
    assert cache.nbytes == 0


def test_cache_is_bounded_in_bytes(chain, cases, monkeypatch):
    """The cache is cleared when it exceeds its byte limit, and the values do
    not change."""
    system, sites, ops, ham = chain
    rho, cases_ops = cases
    limit = 40_000
    monkeypatch.setattr(_cov_fast, "MAX_CACHE_BYTES", limit)
    cache = _cov_fast.DenseTermCache(rho)
    clears = []
    original_clear = cache.clear
    monkeypatch.setattr(cache, "clear", lambda: (clears.append(1), original_clear()))
    largest = 0
    for name in ("ham_squared", "dense_block", "three_body", "hamiltonian"):
        op = cases_ops[name].simplify().flat()
        # hermitian=False: the dense block of the cases is not hermitian.
        value = _cov_fast.fast_cov_prod_sp(rho, op, op, False, cache)
        assert value == pytest.approx(np.real(exact_cov(rho, op, op, sites)), abs=1e-10)
        largest = max(largest, cache.nbytes)
        assert cache.nbytes <= limit
        assert cache.nbytes == _cache_nbytes(cache)
    assert clears, "the limit was never reached: use a smaller one"
    assert largest > 0.5 * limit


def _dense_terms(cases_ops):
    """The dense terms (``BlockOperator``) of some of the operators."""
    terms = []
    for name in ("dense_block", "three_body", "ham_squared"):
        terms.extend(
            term
            for term in _cov_fast._flat_terms(cases_ops[name].simplify().flat())
            if isinstance(term, BlockOperator)
        )
    return terms


@pytest.mark.parametrize("hermitian", [True, False])
def test_pair_kernel_is_a_dot_product_of_cached_vectors(chain, cases, hermitian):
    """``left_vector @ right_vector`` is the trace ``Tr[sigma a^dagger b]``
    (symmetrized if not ``hermitian``), over the overlap of two terms."""
    _, _, _, _ = chain
    rho, cases_ops = cases
    cache = _cov_fast.DenseTermCache(rho)
    terms = _dense_terms(cases_ops)
    assert len(terms) >= 2
    checked = 0
    for term_1 in terms[:4]:
        for term_2 in terms[:4]:
            overlap = tuple(sorted(term_1.acts_over() & term_2.acts_over()))
            if not overlap:
                continue
            red_1 = cache.reduce(term_1, overlap)
            red_2 = cache.reduce(term_2, overlap)
            sigma = cache.sigma_block(overlap)
            if hermitian:
                expected = np.trace(sigma @ red_1 @ red_2)
            else:
                dag = red_1.conj().T
                expected = 0.5 * (
                    np.trace(sigma @ dag @ red_2) + np.trace(sigma @ red_2 @ dag)
                )
            value = cache.left_vector(term_1, overlap, hermitian) @ cache.right_vector(
                term_2, overlap
            )
            assert np.isclose(value, expected, atol=1e-12)
            checked += 1
    assert checked > 0


def test_cache_keys_keep_their_terms_after_a_clear(chain, cases, monkeypatch):
    """When the cache is cleared before a new entry, the id in the key still
    belongs to a term that the cache references, so that it cannot be reused
    by another object."""
    rho, cases_ops = cases
    term = max(_dense_terms(cases_ops), key=lambda t: len(t.acts_over()))
    sites = sorted(term.acts_over())
    overlaps = [(site,) for site in sites] + [tuple(sites[:2]), tuple(sites[1:])]
    assert len(sites) >= 3
    monkeypatch.setattr(_cov_fast, "MAX_CACHE_ENTRIES", 2)
    cache = _cov_fast.DenseTermCache(rho)
    for overlap in overlaps:
        reference = _cov_fast.DenseTermCache(rho).reduce(term, overlap)
        for call in (
            lambda: cache.reduce(term, overlap),
            lambda: cache.left_vector(term, overlap, True),
            lambda: cache.right_vector(term, overlap),
        ):
            call()
            keys = [*cache._reduced, *cache._left, *cache._right]
            assert all(key[0] in cache._terms for key in keys)
        assert np.allclose(cache.reduce(term, overlap), reference)


def _reduce_sequentially(cache, rep, overlap):
    """Reference: contract one site at a time."""
    tensor = rep.tensor
    support = list(rep.support)
    for pos in range(len(support) - 1, -1, -1):
        site = support[pos]
        if site in overlap:
            continue
        n_sites = len(support)
        tensor = np.tensordot(
            tensor, cache.sigma(site).T, axes=([pos, n_sites + pos], [0, 1])
        )
        support.pop(pos)
    n_sites = len(support)
    if n_sites == 0:
        return np.array([[complex(tensor)]])
    order = [support.index(site) for site in overlap]
    tensor = np.transpose(tensor, order + [n_sites + p for p in order])
    dim = int(np.prod(tensor.shape[:n_sites]))
    return tensor.reshape(dim, dim)


def _random_density(rng, dim):
    matrix = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    matrix = matrix @ matrix.conj().T
    return matrix / np.trace(matrix)


@pytest.mark.parametrize(
    "support", [("a",), ("a", "b"), ("c", "a", "b"), ("b", "d", "a", "c")]
)
def test_dense_reduction_matches_the_site_by_site_contraction(support):
    """Sites with different dimensions, states that are not diagonal (and one
    site that is not in the state, so it is maximally mixed), supports in any
    order, and every overlap, in any order."""
    rng = np.random.default_rng(11)
    dims = {"a": 2, "b": 3, "c": 2, "d": 4}
    rho = types.SimpleNamespace(
        site_factors={
            "a": _random_density(rng, 2),
            "b": _random_density(rng, 3),
            "c": _random_density(rng, 2),
        },
        system=types.SimpleNamespace(dimensions=dims),
    )
    cache = _cov_fast.DenseTermCache(rho)
    shape = [dims[site] for site in support]
    tensor = rng.normal(size=shape * 2) + 1j * rng.normal(size=shape * 2)
    rep = _cov_fast._DenseTerm(tuple(support), tensor)
    for size in range(len(support) + 1):
        for overlap in itertools.permutations(sorted(support), size):
            result = cache._reduce_dense(rep, overlap)
            expected = _reduce_sequentially(cache, rep, overlap)
            assert result.shape == expected.shape
            assert np.allclose(result, expected, atol=1e-12), overlap
