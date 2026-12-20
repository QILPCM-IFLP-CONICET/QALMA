"""Reduced states of the SPA state: tomography of one and two sites."""

import numpy as np
import pytest

from qalma.model import build_spin_chain
from qalma.operators import ScalarOperator
from qalma.operators.states import GibbsDensityOperator
from qalma.spa import SPAGibbsDensityOperator
from qalma.tomography import TomographyResult

POINTS = 9

pytestmark = pytest.mark.filterwarnings("ignore:The grid is coarser")


def _trace_distance(left, right):
    return 0.5 * np.abs(np.linalg.eigvalsh(left - right)).sum()


def _build(field):
    system = build_spin_chain(4, field=field)
    hamiltonian = system.global_operator("Hamiltonian")
    return {
        "system": system,
        "sites": sorted(system.sites),
        "exact": GibbsDensityOperator(hamiltonian),
        "spa": SPAGibbsDensityOperator(hamiltonian, points=POINTS),
    }


@pytest.fixture(name="field", scope="module")
def fixture_field():
    """Ring of four spins in a field: the symmetry is U(1)."""
    return _build(0.3)


@pytest.fixture(name="heisenberg", scope="module")
def fixture_heisenberg():
    """Ring of four spins without field: the symmetry is SU(2)."""
    return _build(0.0)


def _distance(case, block):
    block = tuple(block)
    reduced = case["spa"].reduce(frozenset(block))
    exact = case["exact"].partial_trace(frozenset(block))
    return _trace_distance(reduced.to_qutip(block).full(), exact.to_qutip(block).full())


def test_one_site(field):
    """The state of a site is close to the exact one, and it is normalized."""
    site = field["sites"][0]
    reduced = field["spa"].reduce(frozenset([site]))
    assert isinstance(reduced, GibbsDensityOperator)
    assert reduced.acts_over() == frozenset([site])
    assert np.trace(reduced.to_qutip((site,)).full()).real == pytest.approx(1.0)
    assert _distance(field, [site]) < 5e-3
    sz = field["system"].site_operator("Sz", site)
    assert reduced.expect(sz) == pytest.approx(field["exact"].expect(sz), abs=5e-3)


@pytest.mark.parametrize("second, bound", [(1, 4e-2), (2, 3e-2)])
def test_two_sites(field, second, bound):
    """Neighbors and next neighbors, with the U(1) symmetry of the field."""
    sites = field["sites"]
    assert _distance(field, [sites[0], sites[second]]) < bound


def test_reproduces_the_invariant_expectation_values(field):
    """The reduced state has the expectation values that were reconstructed."""
    sites = field["sites"]
    block = (sites[0], sites[1])
    state = field["spa"]
    result = state.tomography(block)
    assert isinstance(result, TomographyResult)
    assert result.converged
    assert len(result.multipliers) == 5  # operators of two spins that commute with Sz
    assert result.rank == 5
    assert result.residual < 1e-9
    assert np.allclose(result.reproduced, result.values, atol=1e-9)
    # An observable of the invariant algebra, from the state and the reduction
    system = field["system"]
    szsz = system.site_operator("Sz", sites[0]) * system.site_operator("Sz", sites[1])
    reduced = state.reduce(block)
    assert reduced.expect(szsz) == pytest.approx(state.expect(szsz), abs=1e-7)


def test_su2_one_site_is_maximally_mixed(heisenberg, monkeypatch):
    """No operator of one site is invariant: nothing is measured."""

    def fail(*args, **kwargs):
        raise AssertionError("expect must not be called")

    monkeypatch.setattr(SPAGibbsDensityOperator, "expect", fail)
    site = heisenberg["sites"][0]
    state = heisenberg["spa"]
    result = state.tomography([site])
    assert result.rank == 0 and result.steps == 0 and result.converged
    reduced = state.reduce([site])
    assert np.allclose(reduced.to_qutip((site,)).full(), np.eye(2) / 2)


def test_su2_two_sites(heisenberg):
    """One operator, ``S_i . S_j``, fixes the state of two sites."""
    sites = heisenberg["sites"]
    block = (sites[0], sites[1])
    state = heisenberg["spa"]
    result = state.tomography(block)
    assert len(result.multipliers) == 1
    assert _distance(heisenberg, block) < 4e-2
    # The state has the symmetry: it commutes with the total spin.
    dense = state.reduce(block).to_qutip(block).full()
    spin = [
        sum(
            heisenberg["system"].site_operator(name, site).to_qutip(block).full()
            for site in block
        )
        for name in ("Sx", "Sy", "Sz")
    ]
    for op in spin:
        assert np.allclose(dense @ op, op @ dense, atol=1e-12)


def test_symmetry_options(field):
    """Without charges the three operators of a site are measured."""
    site = field["sites"][0]
    state = field["spa"]
    assert len(state.tomography([site], charges=("Sz",)).multipliers) == 1
    full = state.tomography([site], charges=())
    assert len(full.multipliers) == 3
    # the symmetry is not imposed, but the state has it
    sx = field["system"].site_operator("Sx", site)
    assert abs(state.reduce([site], charges=()).expect(sx)) < 1e-3


def test_sites_are_given_in_any_form(field):
    """A set, a list in another order or a subsystem give the same state."""
    sites = field["sites"]
    state = field["spa"]
    block = (sites[1], sites[2])
    reference = state.reduce(frozenset(block)).to_qutip(block).full()
    for other in (list(reversed(block)), field["system"].subsystem(frozenset(block))):
        assert np.allclose(state.reduce(other).to_qutip(block).full(), reference)
    assert np.allclose(
        state.partial_trace(frozenset(block)).to_qutip(block).full(), reference
    )


def test_prefactor_is_kept(field):
    """The reduced state has the weight of the state."""
    system = field["system"]
    hamiltonian = system.global_operator("Hamiltonian")
    state = SPAGibbsDensityOperator(hamiltonian, prefactor=2.0, points=POINTS)
    site = field["sites"][0]
    assert state.reduce([site]).prefactor == 2.0
    assert state.tomography([site]).values[0] == pytest.approx(
        field["spa"].tomography([site]).values[0], abs=1e-8
    )


def test_errors(field):
    """More than two sites, unknown sites, empty blocks."""
    state, sites = field["spa"], field["sites"]
    with pytest.raises(NotImplementedError, match="at most 2"):
        state.reduce(frozenset(sites[:3]))
    with pytest.raises(NotImplementedError, match="at most 2"):
        state.partial_trace(frozenset(sites))
    with pytest.raises(ValueError, match="not in the system"):
        state.reduce(["nowhere"])
    with pytest.raises(ValueError, match="no sites"):
        state.tomography([])
    assert isinstance(state.reduce([]), ScalarOperator)
