"""Tests of the Gibbs state in the SPA and the SPA+RPA."""

import numpy as np
import pytest

from qalma.model import build_spin_chain
from qalma.operators.states import GibbsDensityOperator
from qalma.spa import SPAGibbsDensityOperator, SPALattice

POINTS = 15

pytestmark = pytest.mark.filterwarnings("ignore:The grid is coarser")


@pytest.fixture(name="ring")
def fixture_ring():
    """A ring of four spins in a field, its generator and the two states."""
    system = build_spin_chain(4, field=0.3)
    hamiltonian = system.global_operator("Hamiltonian")
    return {
        "system": system,
        "k": hamiltonian,
        "exact": GibbsDensityOperator(hamiltonian),
        "spa": SPAGibbsDensityOperator(hamiltonian, points=POINTS),
    }


def test_is_a_gibbs_state(ring):
    """The state keeps the generator, as the other Gibbs states."""
    state = ring["spa"]
    assert isinstance(state, GibbsDensityOperator)
    assert state.k is ring["k"]
    assert state.acts_over() == ring["exact"].acts_over()
    assert isinstance(state.model, SPALattice)


def test_free_energy_is_minus_log_partition(ring):
    """``free_energy`` is the -ln Z of the approximation, close to the exact one."""
    state = ring["spa"]
    expected = -state.model.log_partition(1.0, points=POINTS).log_z
    assert state.free_energy == pytest.approx(expected, abs=1e-12)
    assert state.normalized
    assert state.free_energy == pytest.approx(ring["exact"].free_energy, abs=0.05)
    # The generator is not shifted: ``logm`` carries the normalization.
    assert state.k is ring["k"]


def test_the_rpa_improves_the_spa(ring):
    """``rpa=False`` is the SPA, worse than the CSPA."""
    spa = SPAGibbsDensityOperator(ring["k"], rpa=False, points=POINTS)
    exact = ring["exact"].free_energy
    assert abs(spa.free_energy - exact) > abs(ring["spa"].free_energy - exact)


def test_local_and_pair_expectation_values(ring):
    """The averages of one and two site operators are close to the exact ones."""
    system, state, exact = ring["system"], ring["spa"], ring["exact"]
    sz0 = system.site_operator("Sz@1[0]")
    sz2 = system.site_operator("Sz@1[2]")
    assert state.expect(sz0) == pytest.approx(exact.expect(sz0), abs=0.01)
    assert state.expect(sz0 * sz2) == pytest.approx(exact.expect(sz0 * sz2), abs=0.01)


def test_expectation_of_the_generator_is_the_energy(ring):
    """<K> by the derivative is the energy of the model at beta = 1."""
    state = ring["spa"]
    energy = state.model.energy(1.0, points=POINTS)
    assert state.expect(ring["k"]) == pytest.approx(energy, abs=2e-3)


def test_non_hermitian_observable_and_containers(ring):
    """The non Hermitian operators are split; dicts and lists give dicts and arrays."""
    system, state = ring["system"], ring["spa"]
    splus = system.site_operator("Splus@1[0]")
    sminus = system.site_operator("Sminus@1[1]")
    sz0 = system.site_operator("Sz@1[0]")
    value = state.expect(splus * sminus)
    assert abs(value.imag) < 1e-6
    # S+_0 S-_1 + h.c. = 2 (Sx Sx + Sy Sy)
    hermitian = state.expect(splus * sminus + (splus * sminus).dag())
    assert hermitian == pytest.approx(2 * value.real, abs=1e-6)
    result = state.expect({"z": sz0, "h": splus * sminus})
    assert set(result) == {"z", "h"}
    array = state.expect([sz0, sz0])
    assert array.shape == (2,)
    assert array[0] == pytest.approx(array[1])


def test_scalar_observable_and_prefactor(ring):
    """A scalar is returned as it is; the prefactor multiplies the averages."""
    system, state = ring["system"], ring["spa"]
    sz0 = system.site_operator("Sz@1[0]")
    double = 2.0 * state
    assert isinstance(double, SPAGibbsDensityOperator)
    assert double.prefactor == 2.0
    assert double.free_energy == pytest.approx(state.free_energy)
    assert double.expect(sz0) == pytest.approx(2 * state.expect(sz0))
    assert (state / 2).prefactor == 0.5
    assert state.expect(0.5 * system.global_operator("Hamiltonian") * 0 + 3.0) == 3.0


def test_log_and_variational_free_energy(ring):
    """log rho = -K - ln Z, and F_var[K] = -ln Z."""
    state = ring["spa"]
    assert state.variational_free_energy(ring["k"]) == pytest.approx(
        state.free_energy, abs=1e-9
    )
    shifted = state.logm()
    assert shifted.acts_over() == state.acts_over()


def test_dense_matrix_is_not_available(ring):
    """The density matrix of the whole system raises ``NotImplementedError``."""
    with pytest.raises(NotImplementedError, match="whole system"):
        ring["spa"].to_qutip()


def test_three_site_observables_are_rejected(ring):
    """The derivative needs an observable of one and two sites."""
    system, state = ring["system"], ring["spa"]
    triple = (
        system.site_operator("Sz@1[0]")
        * system.site_operator("Sz@1[1]")
        * system.site_operator("Sz@1[2]")
    )
    with pytest.raises(NotImplementedError, match="one and two sites"):
        state.expect(triple)


def test_generators_of_three_sites_are_rejected():
    """A generator with terms of three sites has no SPA."""
    system = build_spin_chain(4)
    triple = (
        system.site_operator("Sz@1[0]")
        * system.site_operator("Sz@1[1]")
        * system.site_operator("Sz@1[2]")
    )
    state = SPAGibbsDensityOperator(system.global_operator("Hamiltonian") + triple)
    with pytest.raises(ValueError):
        state.free_energy  # pylint: disable=pointless-statement


def test_numfields_option_is_used(ring):
    """The options are passed to the integral.

    ``numfields=1`` takes one of the three degenerate Neel modes of the ring:
    the state warns about it.
    """
    state = SPAGibbsDensityOperator(ring["k"], numfields=1, points=21)
    with pytest.warns(UserWarning, match="degenerate"):
        assert state.spa_result.n_points == 21
    assert np.isfinite(state.free_energy)


def test_signature_follows_the_gibbs_operators(ring):
    """``system`` is the second positional argument and ``obs_objs`` the observable.

    As in ``GibbsDensityOperator`` and ``RPAGibbsDensityOperator``.
    """
    system = ring["system"]
    state = SPAGibbsDensityOperator(ring["k"], system, 2.0, points=POINTS)
    assert state.system is system
    assert state.prefactor == pytest.approx(2.0)
    site_operator = system.site_operator("Sz", sorted(system.sites)[0])
    assert state.expect(obs_objs=site_operator) == pytest.approx(
        state.expect(site_operator)
    )
