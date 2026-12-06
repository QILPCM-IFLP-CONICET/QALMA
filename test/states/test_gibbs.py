"""Basic unit test for states."""

from test.helper import (
    EXPECTATION_VALUE_TOLERANCE,
    GIBBS_GENERATOR_TESTS,
    OPERATOR_TYPE_CASES,
    PRODUCT_GIBBS_GENERATOR_TESTS,
    SITES,
    check_equality,
    check_operator_equality,
)

import numpy as np
import pytest
from qutip import Qobj

from qalma import settings
from qalma.model import build_system
from qalma.operators import (
    BlockOperator,
    LocalOperator,
    ProductOperator,
    ScalarOperator,
    SumOperator,
)
from qalma.operators.states import (
    BlockDensityOperator,
    DensityOperatorMixin,
    GibbsDensityOperator,
    GibbsProductDensityOperator,
    gibbs as gibbs_module,
)
from qalma.operators.states.utils import safe_exp_and_normalize
from qalma.settings import QALMA_TOLERANCE

# from qalma.settings import VERBOSITY_LEVEL


LARGE_SYSTEM = build_system(
    geometry_name="square lattice",
    model="spin",
    **{"L": 3, "Jz": 1, "Jxy": 1, "ALPHA": 0.2},
)
SZ_00 = LARGE_SYSTEM.site_operator("Sz", "1[0, 0]")
SZ_01 = LARGE_SYSTEM.site_operator("Sz", "1[0, 1]")


def do_test_expect(rho, sigma_dict):
    """Compare expectation values."""
    for obs_name, obs_op in OPERATOR_TYPE_CASES.items():
        rho_obs_expect = rho.expect(obs_op)
        for name, sigma in sigma_dict.items():
            if sigma is None:
                continue

            print("    sigma=", name)
            if hasattr(sigma, "data"):
                rho_obs_result = (obs_op.to_qutip() * sigma).tr()
            else:
                rho_obs_result = sigma.expect(obs_op)

            abs_error = abs(rho_obs_expect - rho_obs_result)
            rel_error = abs_error / (abs(rho_obs_expect + rho_obs_result) + 1.0)
            assert rel_error < EXPECTATION_VALUE_TOLERANCE, (
                f"Operator {obs_name} gives different results for "
                f"the reference (={rho_obs_expect})"
                f" and {name} (={rho_obs_result}). "
                f"Delta={rho_obs_expect-rho_obs_result}"
            )


def do_test_instance(rho) -> None:
    """Parameters
    ----------
    rho : GibbsDensityOperator |GibbsProductDensityOperator
        the state over which implement the tests.

    """
    rho_times_two = 2 * rho
    assert hasattr(
        rho_times_two, "expect"
    ), f"2*{type(rho)} produced {type(rho_times_two)}."
    rho_qutip = rho.to_qutip()
    assert abs(rho.tr() - 1) < QALMA_TOLERANCE
    assert abs(rho_qutip.tr() - 1) < QALMA_TOLERANCE
    rho_0 = rho.partial_trace(frozenset({SITES[0]}))
    print("rho_0", type(rho_0))
    assert isinstance(rho_0, DensityOperatorMixin)
    check_equality(rho_0.to_qutip(), rho_qutip.ptrace([0]), QALMA_TOLERANCE)
    assert isinstance(rho.to_qutip_operator(), BlockDensityOperator)
    rhosq = rho * rho
    rhosq_tr = rhosq.tr()
    assert (
        abs(np.imag(rhosq_tr)) < QALMA_TOLERANCE
    ), f"{rhosq_tr} of type {type(rhosq_tr)} is not a positive number between 0 and 1."
    assert (
        np.real(rhosq_tr) <= 1
    ), f"{rhosq_tr} is not a positive number between 0 and 1."
    assert isinstance(rhosq, (BlockOperator, ProductOperator))
    assert not isinstance(rhosq, DensityOperatorMixin)

    rho_ps = None
    if hasattr(rho, "to_product_state"):
        rho_ps = rho.to_product_state()
        assert abs(rho_ps.tr() - 1) < 1.0e-10

    do_test_expect(
        rho, {"rho_qutip": rho_qutip, "rho_ps": rho_ps, "rho * 2": rho_times_two}
    )


@pytest.mark.parametrize(("key", "k_gen"), list(GIBBS_GENERATOR_TESTS.items()))
def test_gibbs(key, k_gen):
    """Test GibbsDensityOperator."""
    if k_gen is None:
        return

    print(f"test gibbs state from {key}({type(k_gen)})")
    rho = GibbsDensityOperator(k_gen)
    do_test_instance(rho)
    do_test_log(rho)


@pytest.mark.parametrize(("key", "k_gen"), list(PRODUCT_GIBBS_GENERATOR_TESTS.items()))
def test_product_gibbs(key, k_gen):
    """Test GibbsProductDensityOperator."""
    if k_gen is None:
        return

    print(f"test gibbs state from {key} ({type(k_gen)})")
    rho = GibbsProductDensityOperator(k_gen)
    do_test_instance(rho)
    do_test_log(rho)


@pytest.mark.parametrize(("key", "k_gen"), list(PRODUCT_GIBBS_GENERATOR_TESTS.items()))
def test_product_gibbs_with_offset(key, k_gen):
    """Test GibbsProductDensityOperator."""
    if k_gen is None:
        return

    print(f"test gibbs state from {key} ({type(k_gen)})")
    rho = GibbsProductDensityOperator(k_gen + ScalarOperator(4, k_gen.system))
    do_test_instance(rho)
    do_test_log(rho)


@pytest.mark.parametrize(("key", "k_gen"), list(PRODUCT_GIBBS_GENERATOR_TESTS.items()))
def test_product_gibbs_with_dict(key, k_gen):
    """Test GibbsProductDensityOperator."""
    if k_gen is None:
        return

    local_gen_dic = {}
    if isinstance(k_gen, LocalOperator):
        local_gen_dic[k_gen.site] = k_gen.operator_qutip
    elif isinstance(k_gen, ProductOperator):
        if len(k_gen.site_factors) != 0:
            site, op = k_gen.site_factors_qutip.items()
            local_gen_dic[site] = op
    elif isinstance(k_gen, BlockOperator):
        (site,) = k_gen.site_names
        local_gen_dic[site] = k_gen.operator

    elif isinstance(k_gen, SumOperator):
        for term in k_gen.flat().terms:
            if isinstance(term, LocalOperator):
                local_gen_dic[term.site] = term.operator_qutip
            elif isinstance(term, ProductOperator):
                site, op = term.sites_op.items()
                local_gen_dic[site] = op
            elif isinstance(term, BlockOperator):
                (site,) = term.site_names
                local_gen_dic[site] = term.operator

    rho = GibbsProductDensityOperator(local_gen_dic, k_gen.system)
    do_test_instance(rho)
    do_test_log(rho)


def do_test_log(rho):
    """Test the logm method."""
    rho_qutip = rho.to_qutip()
    ln_rho_neg = rho.logm()
    ln_rho_neg_qutip = ln_rho_neg.to_qutip()
    rho_g, ln_z = safe_exp_and_normalize(ln_rho_neg_qutip)
    assert abs(ln_z) < QALMA_TOLERANCE**0.5
    check_operator_equality(rho_qutip, rho_g)
    return rho_g


def test_large_gibbs_pt_1():
    rho = GibbsDensityOperator(SZ_00, system=LARGE_SYSTEM)
    rho_qutip = rho.to_qutip_operator()
    rho_00 = rho.partial_trace(frozenset(["1[0, 0]"]))
    rho_01 = rho.partial_trace(frozenset(["1[0, 1]"]))
    rho_00_01 = rho.partial_trace(frozenset(["1[0, 0]", "1[0, 1]"]))

    rho_00_qutip = rho_qutip.partial_trace(frozenset(["1[0, 0]"]))
    rho_01_qutip = rho_qutip.partial_trace(frozenset(["1[0, 1]"]))
    rho_00_01_qutip = rho_qutip.partial_trace(frozenset(["1[0, 0]", "1[0, 1]"]))

    assert len(rho_00.acts_over()) == 1, "Partial trace on 00 acts over 00."
    assert len(rho_01.acts_over()) == 0, "Partial trace on 01 is the identity."
    assert len(rho_00_01.acts_over()) == 1, "Partial trace on 00 and 01 acts over 00."

    check_operator_equality(rho_00_qutip, rho_00)
    check_operator_equality(rho_01_qutip, rho_01)
    check_operator_equality(rho_00_01_qutip, rho_00_01)


def test_large_gibbs_pt_2():
    rho = GibbsDensityOperator(SZ_00 * SZ_01, system=LARGE_SYSTEM)
    rho_qutip = rho.to_qutip_operator()
    rho_00 = rho.partial_trace(frozenset(["1[0, 0]"]))
    rho_01 = rho.partial_trace(frozenset(["1[1, 0]"]))
    rho_00_10 = rho.partial_trace(frozenset(["1[0, 0]", "1[1, 0]"]))
    rho_00_01 = rho.partial_trace(frozenset(["1[0, 0]", "1[0, 1]"]))

    rho_00_qutip = rho_qutip.partial_trace(frozenset(["1[0, 0]"]))
    rho_01_qutip = rho_qutip.partial_trace(frozenset(["1[1, 0]"]))
    rho_00_10_qutip = rho_qutip.partial_trace(frozenset(["1[0, 0]", "1[1, 0]"]))
    rho_00_01_qutip = rho_qutip.partial_trace(frozenset(["1[0, 0]", "1[0, 1]"]))

    assert len(rho_00.acts_over()) == 1, "Partial trace on 00 acts over 00."
    assert len(rho_01.acts_over()) == 0, "Partial trace on 01 is the identity."
    assert (
        len(rho_00_01.acts_over()) == 2
    ), "Partial trace on 00 and 01 acts over 00 and 01."
    assert len(rho_00_10.acts_over()) == 1, "Partial trace on 00 and 01 acts over 00."
    check_operator_equality(rho_00_qutip, rho_00)
    check_operator_equality(rho_01_qutip, rho_01)
    check_operator_equality(rho_00_01_qutip, rho_00_01)

    print("rho_00_10", rho_00_10.acts_over())
    print("rho_00_10_qutip", rho_00_10_qutip, rho_00_10_qutip.site_names)

    check_operator_equality(rho_00_10_qutip, rho_00_10)


# The dense state of a Gibbs state is computed once and kept.


def _chain_gibbs(length=4):
    """A Gibbs state of a spin chain and its Hamiltonian."""
    system = build_system(
        "chain lattice", "spin", L=length, a=1, J=1, Gamma=0.5, Jz0=1.0, Jxy0=0.7
    )
    hamiltonian = system.global_operator("Hamiltonian")
    return GibbsDensityOperator(1.3 * hamiltonian, system), hamiltonian


def _count_exponentials(monkeypatch):
    """Count the exponentials of the dense state (the cost of the state): the
    calls of ``safe_exp_and_normalize``, which diagonalizes Hermitian operators,
    and the calls of ``qutip.Qobj.expm`` made outside of it."""
    calls = []
    original_expm = Qobj.expm
    original_safe = gibbs_module.safe_exp_and_normalize
    inside = []

    def counting_expm(self, *args, **kwargs):
        if not inside:
            calls.append(self.shape)
        return original_expm(self, *args, **kwargs)

    def counting_safe(operator):
        calls.append(operator.shape)
        inside.append(1)
        try:
            return original_safe(operator)
        finally:
            inside.pop()

    monkeypatch.setattr(Qobj, "expm", counting_expm)
    monkeypatch.setattr(gibbs_module, "safe_exp_and_normalize", counting_safe)
    return calls


def _blocks(sites):
    """Orders and subsets of the sites, as ``to_qutip`` receives them."""
    return [
        None,
        tuple(reversed(sites)),
        (sites[3], sites[1]),
        (sites[2],),
        tuple(sites[:2]),
        (sites[3], sites[0], sites[2]),
    ]


@pytest.mark.parametrize("block_index", range(6))
def test_gibbs_dense_cache_matches_the_uncomputed_state(monkeypatch, block_index):
    """``to_qutip`` returns the same matrix with and without the cache, for
    any order of the sites and for the partial traces."""
    state, _ = _chain_gibbs()
    block = _blocks(sorted(state.system.sites))[block_index]
    with monkeypatch.context() as ctx:
        ctx.setattr(settings, "MAXIMUM_GIBBS_EXACT_PARTIAL_TRACE", 0)
        reference_state, _ = _chain_gibbs()
        reference = reference_state.to_qutip(block)
        assert reference_state._dense_cache is None  # pylint: disable=W0212
    for _ in range(2):  # the first call fills the cache, the second uses it
        result = state.to_qutip(block)
        assert result.dims == reference.dims
        assert np.max(np.abs(result.full() - reference.full())) < 1e-12
    assert state._dense_cache is not None  # pylint: disable=W0212


def test_gibbs_dense_state_is_exponentiated_once(monkeypatch):
    """Expectation values, reductions and matrices of one state share one
    exponential. Without the cache each call (and each term of the
    Hamiltonian in ``expect``) computed it again."""
    state, hamiltonian = _chain_gibbs()
    calls = _count_exponentials(monkeypatch)
    sites = sorted(state.system.sites)
    state.to_qutip()
    state.to_qutip_operator()
    state.partial_trace(frozenset(sites[:2]))
    state.partial_trace(frozenset(sites[2:]))
    state.expect(hamiltonian)
    state.expect(hamiltonian)
    assert len(calls) == 1, calls


def test_gibbs_dense_cache_does_not_change_the_expectation_value(monkeypatch):
    """The value of ``expect`` is the trace of the dense state."""
    state, hamiltonian = _chain_gibbs()
    value = state.expect(hamiltonian)
    reference_state, _ = _chain_gibbs()
    rho = reference_state.to_qutip_operator().to_qutip()
    expected = (rho * hamiltonian.to_qutip(tuple(sorted(state.system.sites)))).tr()
    assert abs(value - expected) < 1e-12


def test_gibbs_dense_cache_is_not_modified_by_the_caller():
    """The matrices returned are copies of the cached one."""
    state, _ = _chain_gibbs()
    first = state.to_qutip()
    reference = first.full().copy()
    first *= 2.0
    second = state.to_qutip()
    assert np.max(np.abs(second.full() - reference)) < 1e-12


def test_gibbs_dense_cache_is_recomputed_when_the_generator_changes():
    """The cache is valid only for the generator it was computed for."""
    state, hamiltonian = _chain_gibbs()
    state.to_qutip()
    new_generator = 0.7 * hamiltonian
    state.k = new_generator
    state.normalized = False
    fresh = GibbsDensityOperator(new_generator, state.system)
    assert np.max(np.abs(state.to_qutip().full() - fresh.to_qutip().full())) < 1e-12


def test_gibbs_dense_cache_is_not_used_above_the_threshold(monkeypatch):
    """The states of more sites than
    ``settings.MAXIMUM_GIBBS_EXACT_PARTIAL_TRACE`` do not keep their matrix."""
    monkeypatch.setattr(settings, "MAXIMUM_GIBBS_EXACT_PARTIAL_TRACE", 3)
    state, _ = _chain_gibbs(4)
    result = state.to_qutip()
    assert state._dense_cache is None  # pylint: disable=W0212
    assert abs(result.tr() - 1.0) < 1e-12
