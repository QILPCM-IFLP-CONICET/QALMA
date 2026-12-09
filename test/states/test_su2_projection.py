"""Tests for ``project_su2``."""

from functools import partial

import numpy as np
import pytest
import qutip

from qalma import build_system
from qalma.operators.states import ProductDensityOperator
from qalma.projections.symmetries import (
    _check_symmetry_projections,
    project_su2,
)

SYSTEM = build_system("chain lattice", "spin", L=4)
SITES = tuple(sorted(SYSTEM.sites))
SX, SY, SZ = (qutip.sigmax() / 2, qutip.sigmay() / 2, qutip.sigmaz() / 2)
TOL = 1e-10


def _local(direction, polarization=0.6):
    """Spin-1/2 state with the given Bloch vector (length ``polarization``)."""
    d = np.asarray(direction, dtype=float)
    d = polarization * d / np.linalg.norm(d)
    return 0.5 * (
        qutip.qeye(2)
        + d[0] * qutip.sigmax()
        + d[1] * qutip.sigmay()
        + d[2] * qutip.sigmaz()
    )


def _state(directions, sites=SITES):
    """Product state; for a subset of the sites, its reduced state."""
    full = ProductDensityOperator(
        {site: _local(d) for site, d in zip(sites, directions)}, system=SYSTEM
    )
    return full if tuple(sites) == SITES else full.partial_trace(frozenset(sites))


def _dense(op, sites):
    return op.to_qutip_operator().to_qutip(sites).full()


def _total(sites, local):
    n = len(sites)
    out = 0
    for i in range(n):
        ops = [qutip.qeye(2)] * n
        ops[i] = local
        out = out + qutip.tensor(*ops)
    return out.full()


DIRECTIONS = [(0, 0, 1), (1, 0.3, -0.2), (-0.4, 1, 0.5), (0.2, -0.7, -1)]


def test_projected_state_is_invariant_and_normalized():
    sigma = _state(DIRECTIONS)
    proj = project_su2(sigma)
    mat = _dense(proj, SITES)
    assert np.trace(mat).real == pytest.approx(1.0, abs=TOL)
    assert np.linalg.norm(mat - mat.conj().T) < TOL
    assert np.linalg.eigvalsh(mat).min() > -TOL
    for local in (SX, SY, SZ):
        s_tot = _total(SITES, local)
        assert np.linalg.norm(mat @ s_tot - s_tot @ mat) < TOL


def test_projection_is_idempotent():
    proj = project_su2(_state(DIRECTIONS))
    again = project_su2(proj)
    assert np.linalg.norm(_dense(proj, SITES) - _dense(again, SITES)) < TOL


def test_expectation_of_invariant_operators_is_unchanged():
    sigma = _state(DIRECTIONS)
    proj = project_su2(sigma)
    heis = sum(_total_pair(i, j) for i, j in ((0, 1), (1, 2), (2, 3)))
    s2 = sum(_total(SITES, loc) @ _total(SITES, loc) for loc in (SX, SY, SZ))
    for op in (heis, s2):
        before = np.trace(_dense(sigma, SITES) @ op).real
        after = np.trace(_dense(proj, SITES) @ op).real
        assert after == pytest.approx(before, abs=1e-9)


def _total_pair(i, j, n=4):
    out = 0
    for loc in (SX, SY, SZ):
        ops = [qutip.qeye(2)] * n
        ops[i], ops[j] = loc, loc
        out = out + qutip.tensor(*ops)
    return out.full()


def test_invariant_state_is_not_changed():
    mixed = ProductDensityOperator({}, system=SYSTEM)
    assert (
        np.linalg.norm(_dense(project_su2(mixed), SITES) - _dense(mixed, SITES)) < TOL
    )


def test_two_sites_closed_form():
    """twirl(rho) = Tr[P_t rho]/3 P_t + Tr[P_s rho] P_s."""
    sites = SITES[:2]
    sigma = _state(DIRECTIONS[:2], sites)
    mat = _dense(sigma, sites)
    singlet = qutip.ket2dm(
        (qutip.basis([2, 2], [0, 1]) - qutip.basis([2, 2], [1, 0])).unit()
    ).full()
    triplet = np.eye(4) - singlet
    expected = (
        np.trace(triplet @ mat).real / 3 * triplet
        + np.trace(singlet @ mat).real * singlet
    )
    got = _dense(project_su2(sigma), sites)
    assert np.linalg.norm(got - expected) < TOL


def test_matches_explicit_haar_quadrature():
    """Independent check with Euler angles on a uniform grid + Gauss-Legendre."""
    sites = SITES[:3]
    sigma = _state(DIRECTIONS[:3], sites)
    mat = _dense(sigma, sites)
    sy, sz = _total(sites, SY), _total(sites, SZ)
    evy, vy = np.linalg.eigh(sy)
    evz, vz = np.linalg.eigh(sz)

    def rot(vals, vecs, angle):
        return (vecs * np.exp(-1j * angle * vals)) @ vecs.conj().T

    nodes, w = np.polynomial.legendre.leggauss(12)
    betas = np.arccos(nodes)  # Haar weight sin(beta) dbeta = dx
    n_ang = 8
    angles = 2 * np.pi * np.arange(n_ang) / n_ang
    acc = 0
    for b, wb in zip(betas, w):
        ry = rot(evy, vy, b)
        for a in angles:
            for g in angles:
                u = rot(evz, vz, a) @ ry @ rot(evz, vz, g)
                acc = acc + wb / 2 / n_ang**2 * (u @ mat @ u.conj().T)
    got = _dense(project_su2(sigma), sites)
    assert np.linalg.norm(got - acc) < 1e-9


def test_marginal_of_projection_is_projection_of_marginal():
    sigma = _state(DIRECTIONS)
    full = _dense(project_su2(sigma), SITES)
    sub = SITES[:2]
    marginal_of_proj = qutip.Qobj(full, dims=[[2] * 4, [2] * 4]).ptrace([0, 1]).full()
    proj_of_marginal = _dense(project_su2(sigma.partial_trace(frozenset(sub))), sub)
    assert np.linalg.norm(marginal_of_proj - proj_of_marginal) < TOL


def test_entropy_does_not_decrease():
    sigma = _state(DIRECTIONS)
    s0 = qutip.entropy_vn(qutip.Qobj(_dense(sigma, SITES)))
    s1 = qutip.entropy_vn(qutip.Qobj(_dense(project_su2(sigma), SITES)))
    assert s1 >= s0 - 1e-9


def test_valid_as_symmetry_projection_and_bad_names():
    assert _check_symmetry_projections((project_su2,)) == (project_su2,)
    with pytest.raises(ValueError):
        project_su2(_state(DIRECTIONS), op_names=("Sx", "Sy", "Sy"))
    partial(project_su2, op_names=("Sx", "Sy", "Sz"))
