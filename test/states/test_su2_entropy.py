"""Tests for the entropy of SU(2)-restored product states."""

import numpy as np
import pytest
import qutip

from qalma import build_system
from qalma.meanfield import compute_free_energy, variational_mfa
from qalma.operators.states import ProductDensityOperator
from qalma.projections import (
    project_su2,
    su2_orbit_scale,
    su2_restored_entropy,
    su2_restored_statistics,
)

TOL = 1e-9


def _system(n):
    return build_system("chain lattice", "spin", L=n)


def _sites(system):
    from qalma.projections.su2_entropy import _sorted_sites

    return _sorted_sites(ProductDensityOperator({}, system=system))


def _bloch_state(system, vectors):
    sites = _sites(system)
    return ProductDensityOperator(
        {
            site: 0.5
            * (
                qutip.qeye(2)
                + v[0] * qutip.sigmax()
                + v[1] * qutip.sigmay()
                + v[2] * qutip.sigmaz()
            )
            for site, v in zip(sites, vectors)
        },
        system=system,
    )


def _random_vectors(n, seed=3, length=0.7):
    rng = np.random.default_rng(seed)
    vecs = rng.normal(size=(n, 3))
    return length * vecs / np.linalg.norm(vecs, axis=1)[:, None]


def _entropy(mat):
    w = np.linalg.eigvalsh(mat)
    w = w[w > 1e-15]
    return float(-(w * np.log(w)).sum())


@pytest.mark.parametrize("n", [4, 6])
def test_statistics_match_dense_projection(n):
    system = _system(n)
    sigma = _bloch_state(system, _random_vectors(n))
    k = 1.3 * system.global_operator("Hamiltonian")
    sites = _sites(system)
    stats = su2_restored_statistics(sigma, k)

    dense = project_su2(sigma).to_qutip_operator().to_qutip(sites).full()
    k_dense = k.to_qutip(sites).full()
    evals = np.linalg.eigvalsh(k_dense)
    log_z = float(np.log(np.exp(-evals).sum()))
    w, u = np.linalg.eigh(dense)
    w = np.clip(w, 1e-300, None)
    f_op = u.conj().T @ ((u * np.log(w)) @ u.conj().T + k_dense) @ u
    f_mean = float(np.sum(w * np.diag(f_op).real))
    f_var = float(np.sum(w * np.diag(f_op @ f_op).real)) - f_mean**2

    assert stats.entropy == pytest.approx(_entropy(dense), abs=TOL)
    assert stats.free_energy == pytest.approx(f_mean, abs=TOL)
    assert stats.variance == pytest.approx(f_var, abs=TOL)
    assert stats.log_z == pytest.approx(log_z, abs=TOL)
    assert stats.relative_entropy == pytest.approx(f_mean + log_z, abs=TOL)
    assert sum(stats.weights.values()) == pytest.approx(1.0, abs=TOL)
    assert stats.entropy_gain > 0


def test_entropy_only_matches_statistics():
    system = _system(4)
    sigma = _bloch_state(system, _random_vectors(4, seed=5))
    k = system.global_operator("Hamiltonian")
    entropy, gain, weights = su2_restored_entropy(sigma)
    stats = su2_restored_statistics(sigma, k)
    assert entropy == pytest.approx(stats.entropy, abs=TOL)
    assert gain == pytest.approx(stats.entropy_gain, abs=TOL)
    assert weights == pytest.approx(stats.weights)


def test_invariant_state_has_no_gain():
    system = _system(4)
    mixed = ProductDensityOperator({}, system=system)
    entropy, gain, weights = su2_restored_entropy(mixed)
    assert gain == pytest.approx(0.0, abs=TOL)
    assert entropy == pytest.approx(4 * np.log(2), abs=TOL)
    assert su2_orbit_scale(mixed)[0] == 0


@pytest.mark.parametrize("n", [3, 4, 6])
def test_ferromagnetic_state_gain_is_log_multiplet(n):
    """The twirl of |up...up> is the identity on the J=N/2 multiplet."""
    system = _system(n)
    sigma = _bloch_state(system, [(0, 0, 1)] * n)
    entropy, gain, weights = su2_restored_entropy(sigma)
    assert gain == pytest.approx(np.log(n + 1), abs=TOL)
    assert weights[n / 2] == pytest.approx(1.0, abs=TOL)


def test_orbit_scale():
    system = _system(4)
    neel = _bloch_state(system, [(0, 0, 1), (0, 0, -1)] * 2)
    d, x = su2_orbit_scale(neel)
    assert d == 2 and x == pytest.approx(4.0)  # F = diag(N, N, 0)
    generic = _bloch_state(system, _random_vectors(4))
    assert su2_orbit_scale(generic)[0] == 3


def test_neel_gain_grows_as_log():
    """Delta S - ln N approaches 1 - ln 2 for a Neel state."""
    values = []
    for n in (4, 6, 8):
        system = _system(n)
        vecs = [(0, 0, (-1) ** i) for i in range(n)]
        _, gain, _ = su2_restored_entropy(_bloch_state(system, vecs))
        values.append(gain - np.log(n))
    assert np.all(np.diff(values) < 0)
    assert values[-1] == pytest.approx(1 - np.log(2), abs=0.1)


def test_variational_mfa_gain_reduces_free_energy():
    system = _system(6)
    k = 4.0 * system.global_operator("Hamiltonian")
    sigma = variational_mfa(k, numfields=3)
    stats = su2_restored_statistics(sigma, k)
    assert stats.entropy_gain > 0
    # F[sigma_SR] = F[sigma] - Delta S, and the restoration lowers F
    f_mf = compute_free_energy(sigma, k)
    assert stats.free_energy == pytest.approx(f_mf - stats.entropy_gain, abs=1e-7)
    assert stats.free_energy < f_mf


def _spin1_state(n, kets):
    system = build_system("chain lattice", "spin", L=n, local_S=1)
    sites = _sites(system)
    return ProductDensityOperator(
        {site: qutip.ket2dm(ket) for site, ket in zip(sites, kets)}, system=system
    )


def test_orbit_scale_spin_one():
    """Quantum Fisher information for spin 1: |m=1> and |m=0> (zero dipole)."""
    n = 4
    up, zero = qutip.basis(3, 0), qutip.basis(3, 1)  # Sz = (1, 0, -1)
    d, x = su2_orbit_scale(_spin1_state(n, [up] * n))
    assert d == 2 and x == pytest.approx(2 * n)  # F = diag(2N, 2N, 0)
    d, x = su2_orbit_scale(_spin1_state(n, [zero] * n))
    assert d == 2 and x == pytest.approx(4 * n)  # F = diag(4N, 4N, 0)


def test_orbit_scale_spin_one_generic_and_invariant():
    rng = np.random.default_rng(7)
    kets = [
        qutip.Qobj(rng.normal(size=3) + 1j * rng.normal(size=3)).unit()
        for _ in range(3)
    ]
    assert su2_orbit_scale(_spin1_state(3, kets))[0] == 3
    system = build_system("chain lattice", "spin", L=3, local_S=1)
    assert su2_orbit_scale(ProductDensityOperator({}, system=system))[0] == 0


def test_orbit_scale_mixed_spin_half_matches_bloch_formula():
    """F_ab = sum_i (|r_i|^2 delta_ab - r_ia r_ib) for spin 1/2."""
    system = _system(4)
    vecs = _random_vectors(4, seed=11, length=0.6)
    d, x = su2_orbit_scale(_bloch_state(system, vecs))
    fisher = sum((v @ v) * np.eye(3) - np.outer(v, v) for v in vecs)
    eigs = np.linalg.eigvalsh(fisher)
    assert d == 3
    assert x == pytest.approx(float(np.exp(np.mean(np.log(eigs)))), rel=1e-8)


def test_orbit_scale_bad_operator_names():
    system = _system(4)
    sigma = _bloch_state(system, _random_vectors(4))
    with pytest.raises(ValueError):
        su2_orbit_scale(sigma, op_names=("Sx", "Sy", "Sy"))


def test_exact_sectors_reject_higher_spin():
    sigma = _spin1_state(3, [qutip.basis(3, 0)] * 3)
    with pytest.raises(ValueError):
        su2_restored_entropy(sigma)


def test_errors():
    system = _system(4)
    sigma = _bloch_state(system, _random_vectors(4))
    # Ising-like generator: not SU(2) invariant
    with pytest.raises(ValueError):
        su2_restored_statistics(sigma, system.global_operator("Sz"))
    with pytest.raises(ValueError):
        su2_restored_entropy(sigma, max_sites=3)
