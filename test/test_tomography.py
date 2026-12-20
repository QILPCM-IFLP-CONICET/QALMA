"""Max-Ent tomography: the state of maximum entropy with given expectation values."""

import numpy as np
import pytest
import qutip

from qalma.model import build_spin_chain, build_system
from qalma.operators.product import ScalarOperator
from qalma.operators.states.gibbs import GibbsDensityOperator
from qalma.tomography import (
    TomographyResult,
    _covariance,
    _means,
    _rotate,
    _spectral,
    maxent_tomography,
)

PAULIS = ("Sx", "Sy", "Sz")


def _two_spins(local_spin=None):
    """Two sites and the 15 operators that span the algebra of two spins 1/2."""
    if local_spin is None:
        system = build_spin_chain(2)
    else:
        system = build_system("chain lattice", "spin", L=2, J=1, local_S=local_spin)
    site_a, site_b = sorted(system.sites)
    return system, site_a, site_b


def _complete_set(system, site_a, site_b):
    """Single-site and two-site products of the components of the spin."""
    first = {name: system.site_operator(name, site_a) for name in PAULIS}
    second = {name: system.site_operator(name, site_b) for name in PAULIS}
    operators = list(first.values()) + list(second.values())
    for name_a in PAULIS:
        for name_b in PAULIS:
            operators.append(first[name_a] * second[name_b])
    return operators


def _expectations(state_dense, operators, block=None):
    """Expectation values of the operators in a dense state."""
    return [float(np.real((state_dense * op.to_qutip(block)).tr())) for op in operators]


def _thermal(hamiltonian, beta):
    """The dense Gibbs state."""
    dense = (-beta * hamiltonian.to_qutip()).expm()
    return dense / dense.tr()


def test_a_spin_has_the_analytic_multiplier():
    """For ``rho ~ exp(-lambda Sz)`` it is ``<Sz> = -tanh(lambda / 2) / 2``."""
    system, site, _ = _two_spins()
    sz = system.site_operator("Sz", site)
    result = maxent_tomography([sz], [0.25], system)
    assert isinstance(result, TomographyResult)
    assert isinstance(result.state, GibbsDensityOperator)
    assert result.converged
    assert result.multipliers[0] == pytest.approx(-np.log(3.0), abs=1e-10)
    assert result.sites == (site,)
    dense = result.state.to_qutip((site,))
    expected = qutip.qeye(2) / 2 + 2 * 0.25 * sz.to_qutip((site,))
    assert np.abs((dense - expected).full()).max() < 1e-10


def test_the_complete_set_of_operators_reconstructs_the_state():
    """With all the operators of two spins, any state is a Max-Ent state."""
    system, site_a, site_b = _two_spins()
    operators = _complete_set(system, site_a, site_b)
    hamiltonian = system.global_operator("Hamiltonian")
    exact = _thermal(hamiltonian, 1.3)
    result = maxent_tomography(operators, _expectations(exact, operators), system)
    assert result.converged
    assert result.residual < 1e-10
    assert result.rank == 15
    assert result.steps <= 12
    reconstructed = result.state.to_qutip()
    assert np.abs((reconstructed - exact).full()).max() < 1e-9


def test_the_energy_alone_gives_a_thermal_state():
    """With only ``H``, the Max-Ent state is the Gibbs state: ``lambda = beta``."""
    system, _, _ = _two_spins()
    hamiltonian = system.global_operator("Hamiltonian")
    exact = _thermal(hamiltonian, 0.7)
    (energy,) = _expectations(exact, [hamiltonian])
    result = maxent_tomography([hamiltonian], [energy], system)
    assert result.converged
    assert result.multipliers[0] == pytest.approx(0.7, abs=1e-9)
    assert np.abs((result.state.to_qutip() - exact).full()).max() < 1e-9


def test_the_expectation_values_of_the_state_are_the_ones_asked_for():
    """The state of QALMA, built from the generator, reproduces the values."""
    system, site_a, site_b = _two_spins()
    operators = _complete_set(system, site_a, site_b)
    exact = _thermal(system.global_operator("Hamiltonian"), 2.0)
    values = _expectations(exact, operators)
    result = maxent_tomography(operators, values, system)
    for index in (0, 5, 8, 14):
        assert result.state.expect(operators[index]) == pytest.approx(
            values[index], abs=1e-9
        )
        assert result.reproduced[index] == pytest.approx(values[index], abs=1e-9)


def test_without_information_on_the_correlations_there_are_none():
    """Max-Ent with the two magnetizations only: a product state."""
    system, site_a, site_b = _two_spins()
    sz_a = system.site_operator("Sz", site_a)
    sz_b = system.site_operator("Sz", site_b)
    result = maxent_tomography([sz_a, sz_b], [0.3, -0.1], system)
    assert result.converged
    dense = result.state.to_qutip((site_a, site_b))
    assert (
        dense * (sz_a * sz_b).to_qutip((site_a, site_b))
    ).tr().real == pytest.approx(0.3 * -0.1, abs=1e-9)
    first = result.state.to_qutip((site_a,))
    second = result.state.to_qutip((site_b,))
    assert np.abs((dense - qutip.tensor(first, second)).full()).max() < 1e-9


def test_a_spin_one_with_an_anisotropy():
    """Two operators on a site of dimension three: ``Sz`` and ``Sz^2``."""
    system, site, _ = _two_spins(local_spin=1)
    sz = system.site_operator("Sz", site)
    sz2 = sz * sz
    generator = 0.4 * sz + 0.9 * sz2
    exact = (-generator.to_qutip((site,))).expm()
    exact = exact / exact.tr()
    result = maxent_tomography(
        [sz, sz2], _expectations(exact, [sz, sz2], (site,)), system
    )
    assert result.converged
    assert result.multipliers == pytest.approx([0.4, 0.9], abs=1e-8)
    assert np.abs((result.state.to_qutip((site,)) - exact).full()).max() < 1e-9


def test_redundant_operators_are_allowed_if_they_are_consistent():
    """``Sz`` and ``2 Sz`` with consistent values: a rank of one."""
    system, site, _ = _two_spins()
    sz = system.site_operator("Sz", site)
    result = maxent_tomography([sz, 2 * sz], [0.2, 0.4], system)
    assert result.converged
    assert result.rank == 1
    reference = maxent_tomography([sz], [0.2], system)
    assert (
        np.abs(
            (result.state.to_qutip((site,)) - reference.state.to_qutip((site,))).full()
        ).max()
        < 1e-9
    )


def test_inconsistent_redundant_operators_do_not_converge():
    """No state has ``<Sz> = 0.1`` and ``<2 Sz> = 0.3``.

    The iteration goes to the least squares compromise, ``<Sz> = 0.14``, which
    is wrong by 0.04 and 0.02 in the two values.
    """
    system, site, _ = _two_spins()
    sz = system.site_operator("Sz", site)
    with pytest.warns(UserWarning, match="did not converge"):
        result = maxent_tomography([sz, 2 * sz], [0.1, 0.3], system, max_steps=30)
    assert not result.converged
    assert result.residual == pytest.approx(0.04, abs=1e-6)
    assert result.reproduced[0] == pytest.approx(0.14, abs=1e-6)


def test_values_outside_the_allowed_range_do_not_converge():
    """The eigenvalues of ``Sz`` are +-1/2: ``<Sz> = 0.7`` is not possible."""
    system, site, _ = _two_spins()
    sz = system.site_operator("Sz", site)
    with pytest.warns(UserWarning, match="did not converge"):
        result = maxent_tomography([sz], [0.7], system, max_steps=30)
    assert not result.converged


def test_close_to_a_pure_state_the_multipliers_are_large():
    """``<Sz> = 1/2 - p`` is a spin with a down population ``p``.

    Then ``exp(-lambda)`` is ``(1 - p) / p``. The tolerance is absolute, on the
    expectation value, so the multiplier is as accurate as ``1e-10 / p``.
    """
    system, site, _ = _two_spins()
    sz = system.site_operator("Sz", site)
    population = 1e-6
    result = maxent_tomography([sz], [0.5 - population], system)
    assert result.converged
    assert result.multipliers[0] == pytest.approx(
        -np.log((1 - population) / population), abs=1e-3
    )


def test_an_initial_guess_that_is_the_solution_needs_no_steps():
    system, site_a, site_b = _two_spins()
    operators = _complete_set(system, site_a, site_b)
    exact = _thermal(system.global_operator("Hamiltonian"), 1.1)
    values = _expectations(exact, operators)
    first = maxent_tomography(operators, values, system)
    again = maxent_tomography(operators, values, system, initial=first.multipliers)
    assert again.converged
    assert again.steps == 0


def test_the_sites_can_be_larger_than_the_support_of_the_operators():
    """The state is the same, and ``ln Z`` has the ``ln 2`` of the other site."""
    system, site_a, site_b = _two_spins()
    sz = system.site_operator("Sz", site_a)
    small = maxent_tomography([sz], [0.2], system)
    large = maxent_tomography([sz], [0.2], system, sites=(site_a, site_b))
    assert large.sites == (site_a, site_b)
    assert large.log_partition == pytest.approx(small.log_partition + np.log(2.0))
    assert large.multipliers == pytest.approx(small.multipliers)


def test_an_operator_proportional_to_the_identity_has_a_fixed_value():
    system, site, _ = _two_spins()
    sz = system.site_operator("Sz", site)
    identity = ScalarOperator(3.0, system)
    result = maxent_tomography([sz, identity], [0.2, 3.0], system)
    assert result.converged
    assert result.rank == 1
    with pytest.raises(ValueError, match="proportional to the identity"):
        maxent_tomography([sz, identity], [0.2, 2.0], system)


def test_the_input_is_checked():
    system, site_a, site_b = _two_spins()
    sz = system.site_operator("Sz", site_a)
    splus = system.site_operator("Splus", site_a)
    with pytest.raises(ValueError, match="not Hermitian"):
        maxent_tomography([splus], [0.0], system)
    with pytest.raises(ValueError, match="1 operators and 2 values"):
        maxent_tomography([sz], [0.1, 0.2], system)
    with pytest.raises(ValueError, match="real"):
        maxent_tomography([sz], [0.1 + 0.2j], system)
    with pytest.raises(ValueError, match="not in `sites`"):
        maxent_tomography([sz], [0.1], system, sites=(site_b,))
    with pytest.raises(ValueError, match="any site"):
        maxent_tomography([ScalarOperator(1.0, system)], [1.0], system)
    with pytest.raises(ValueError, match="At least one"):
        maxent_tomography([], [], system)
    with pytest.raises(ValueError, match="one multiplier"):
        maxent_tomography([sz], [0.1], system, initial=[0.0, 0.0])


def test_the_hessian_is_the_kubo_mori_covariance():
    """``d<O_a>/d lambda_b = -G_ab``, by finite differences."""
    rng = np.random.default_rng(7)
    dim, n_ops = 4, 3
    raw = rng.normal(size=(n_ops, dim, dim)) + 1j * rng.normal(size=(n_ops, dim, dim))
    matrices = 0.5 * (raw + raw.conj().transpose(0, 2, 1))
    multipliers = rng.normal(size=n_ops)

    def means_at(lam):
        _, populations, vectors = _spectral(matrices, lam)
        return _means(_rotate(matrices, vectors), populations)

    _, populations, vectors = _spectral(matrices, multipliers)
    rotated = _rotate(matrices, vectors)
    covariance = _covariance(rotated, populations, _means(rotated, populations))
    step = 1e-5
    numeric = np.empty((n_ops, n_ops))
    for index in range(n_ops):
        shift = np.zeros(n_ops)
        shift[index] = step
        numeric[:, index] = (
            means_at(multipliers + shift) - means_at(multipliers - shift)
        ) / (2 * step)
    assert np.abs(numeric + covariance).max() < 1e-7
    assert np.allclose(covariance, covariance.T)
    assert np.linalg.eigvalsh(covariance).min() > -1e-12


@pytest.mark.parametrize("exponent", [0.3, 1.0, 2.0, 4.0])
def test_random_mixed_states_are_reconstructed(exponent):
    """From the almost maximally mixed to the almost pure.

    The spectrum is ``u ** exponent``, with ``u`` uniform: the larger the
    exponent, the smaller the smaller eigenvalues. A full rank state is a Max-Ent
    state of the complete set of operators.
    """
    system, site_a, site_b = _two_spins()
    operators = _complete_set(system, site_a, site_b)
    rng = np.random.default_rng(11)
    for _ in range(5):
        weights = rng.random(4) ** exponent
        weights = weights / weights.sum()
        unitary = qutip.rand_unitary(4, seed=int(rng.integers(1 << 30)))
        exact = unitary * qutip.Qobj(np.diag(weights), dims=[[4], [4]]) * unitary.dag()
        exact = qutip.Qobj(exact.full(), dims=[[2, 2], [2, 2]])
        result = maxent_tomography(
            operators, _expectations(exact, operators), system, max_steps=200
        )
        assert result.converged
        assert result.steps <= 40
        assert np.abs((result.state.to_qutip() - exact).full()).max() < 1e-6
