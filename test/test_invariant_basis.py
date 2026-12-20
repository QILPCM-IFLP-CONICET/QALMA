"""Bases of operators invariant under a symmetry of the block."""

from math import comb

import numpy as np
import pytest
import qutip

from qalma import settings
from qalma.model import build_system
from qalma.operators.states.block import BlockDensityOperator
from qalma.operators.states.gibbs import GibbsDensityOperator
from qalma.projections import (
    project_conserved_quantity,
    project_parity_like,
    project_su2,
    project_time_reversal,
)
from qalma.projections.invariants import conserved_charges, invariant_operator_basis

SPIN = ("Sx", "Sy", "Sz")


def _chain(length, **kwargs):
    return build_system("chain lattice", "spin", L=length, J=1, **kwargs)


@pytest.fixture(name="parity_system")
def _parity_system():
    """A system of spins 1/2 with the spin flip ``ParityX`` as local operator."""

    def build(length):
        system = _chain(length)
        operators = system.spec["model"].site_basis["0"]["operators"]
        operators["ParityX"] = qutip.sigmax()
        return system, operators

    registered = []

    def factory(length):
        system, operators = build(length)
        registered.append(operators)
        return system

    yield factory
    for operators in registered:
        operators.pop("ParityX", None)


def _matrices(basis, block):
    return [op.to_qutip(block).full() for op in basis]


def _random_state(system, block, seed):
    dims = [int(system.dimensions[site]) for site in block]
    size = int(np.prod(dims))
    rng = np.random.default_rng(seed)
    mat = rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))
    rho = mat @ mat.conj().T
    rho /= np.trace(rho).real
    names = {site: pos for pos, site in enumerate(block)}
    state = BlockDensityOperator(
        qutip.Qobj(rho, dims=[dims, dims]), system, names=names, normalized=True
    )
    return rho, state


def _expansion(basis, block, rho):
    """``1/D + sum_a Tr(rho O_a) O_a``."""
    size = rho.shape[0]
    result = np.eye(size, dtype=complex) / size
    for matrix in _matrices(basis, block):
        result = result + np.trace(rho @ matrix).real * matrix
    return result


# ----------------------------------------------------------------------
# Number of invariant operators
# ----------------------------------------------------------------------


@pytest.mark.parametrize("length", [1, 2, 3, 4])
def test_u1_counts(length):
    """Operators that commute with the total ``Sz`` of spins 1/2."""
    system = _chain(length)
    basis = invariant_operator_basis(system, sorted(system.sites), charges=("Sz",))
    assert len(basis) == comb(2 * length, length) - 1


@pytest.mark.parametrize("length, expected", [(1, 0), (2, 1), (3, 4), (4, 13)])
def test_su2_counts(length, expected):
    """The invariants of SU(2) are sums over the multiplets of total spin."""
    system = _chain(length)
    basis = invariant_operator_basis(system, sorted(system.sites), charges=SPIN)
    assert len(basis) == expected


@pytest.mark.parametrize("length", [1, 2, 3])
def test_without_symmetry_all_operators(length):
    system = _chain(length)
    basis = invariant_operator_basis(system, sorted(system.sites))
    assert len(basis) == 4**length - 1


def test_parity_and_time_reversal_counts(parity_system):
    system = parity_system(2)
    sites = sorted(system.sites)
    assert len(invariant_operator_basis(system, sites, parities=("ParityX",))) == 7
    assert (
        len(
            invariant_operator_basis(
                system, sites, charges=("Sz",), parities=("ParityX",)
            )
        )
        == 2
    )
    assert len(invariant_operator_basis(system, sites, time_reversal=True)) == 9
    assert (
        len(
            invariant_operator_basis(system, sites, charges=("Sz",), time_reversal=True)
        )
        == 4
    )


def test_spin_one():
    """One spin 1: ``Sz`` and ``Sz^2`` commute with ``Sz``; nothing with SU(2)."""
    system = _chain(2, local_S=1)
    sites = sorted(system.sites)
    first = (sites[0],)
    one = invariant_operator_basis(system, first, charges=("Sz",))
    assert len(one) == 2
    szz = system.site_operator("Sz", sites[0]).to_qutip(first).full()
    span = np.array(
        [m.flatten() for m in _matrices(one, first)]
        + [szz.flatten(), (szz @ szz).flatten()]
    )
    # Sz and Sz^2 belong to the span of the basis
    assert np.linalg.matrix_rank(span, tol=1e-10) == 3  # 2 + the identity part of Sz^2
    assert not invariant_operator_basis(system, first, charges=SPIN)
    # Two spins 1: the total spin is 0, 1 or 2.
    assert len(invariant_operator_basis(system, sites, charges=SPIN)) == 2


# ----------------------------------------------------------------------
# Properties of the operators
# ----------------------------------------------------------------------


@pytest.mark.parametrize("charges", [(), ("Sz",), SPIN])
def test_orthonormal_hermitian_traceless(charges):
    system = _chain(3)
    block = tuple(sorted(system.sites))
    basis = invariant_operator_basis(system, block, charges=charges)
    mats = _matrices(basis, block)
    gram = np.array([[np.trace(a @ b) for b in mats] for a in mats])
    assert np.allclose(gram, np.eye(len(mats)), atol=1e-12)
    for mat in mats:
        assert np.allclose(mat, mat.conj().T, atol=1e-13)
        assert abs(np.trace(mat)) < 1e-12


@pytest.mark.parametrize("charges", [("Sz",), SPIN])
def test_operators_commute_with_the_charges(charges):
    system = _chain(3)
    block = tuple(sorted(system.sites))
    for op in _matrices(
        invariant_operator_basis(system, block, charges=charges), block
    ):
        for name in charges:
            charge = sum(
                system.site_operator(name, site).to_qutip(block).full()
                for site in block
            )
            assert np.allclose(op @ charge - charge @ op, 0, atol=1e-12)


def test_block_in_another_order_and_inside_a_system():
    """The block can be any subset, and its operators are placed by name."""
    system = _chain(4)
    sites = sorted(system.sites)
    block = (sites[2], sites[0])
    basis = invariant_operator_basis(system, block, charges=("Sz",))
    assert len(basis) == 5
    charge = sum(system.site_operator("Sz", s).to_qutip(block).full() for s in block)
    for op in basis:
        assert op.acts_over() <= set(block)
        mat = op.to_qutip(block).full()
        assert np.allclose(mat @ charge - charge @ mat, 0, atol=1e-12)


def test_ordered_by_support():
    """First the operators of one site, then of pairs, then of three."""
    system = _chain(3)
    sites = tuple(sorted(system.sites))
    spin = [
        [system.site_operator(name, site).to_qutip(sites).full() for name in SPIN]
        for site in sites
    ]

    def support(mat):
        found = set()
        for pos, ops in enumerate(spin):
            if any(not np.allclose(mat @ op - op @ mat, 0, atol=1e-10) for op in ops):
                found.add(pos)
        return len(found)

    basis = invariant_operator_basis(system, sites, charges=("Sz",))
    supports = [support(mat) for mat in _matrices(basis, sites)]
    assert supports == sorted(supports)
    assert [supports.count(k) for k in (1, 2, 3)] == [3, 9, 7]


def test_max_support():
    system = _chain(3)
    sites = tuple(sorted(system.sites))
    full = invariant_operator_basis(system, sites, charges=("Sz",))
    for support, expected in ((1, 3), (2, 12), (3, 19)):
        part = invariant_operator_basis(
            system, sites, charges=("Sz",), max_support=support
        )
        assert len(part) == expected
        for op_part, op_full in zip(part, full):
            assert np.allclose(
                op_part.to_qutip(sites).full(), op_full.to_qutip(sites).full()
            )


# ----------------------------------------------------------------------
# Completeness: the invariant part of a state is its expansion
# ----------------------------------------------------------------------


@pytest.mark.parametrize("length", [1, 2, 3])
def test_expansion_of_a_symmetric_thermal_state(length):
    """The reduced state of a state with the symmetry is in the span."""
    system = build_system("chain lattice", "spin", L=5, J=0.7, h=0.3)
    sites = sorted(system.sites)
    hamiltonian = system.global_operator("Hamiltonian").to_qutip(tuple(sites))
    rho = (-1.3 * hamiltonian).expm()
    rho = rho / rho.tr()
    block = tuple(sites[1 : 1 + length])
    reduced = rho.ptrace([sites.index(site) for site in block]).full()
    basis = invariant_operator_basis(system, block, charges=("Sz",))
    assert len(basis) < 4**length - 1 or length == 1
    assert np.allclose(_expansion(basis, block, reduced), reduced, atol=1e-13)


@pytest.mark.parametrize("length", [2, 3])
def test_expansion_is_the_projection_on_the_symmetry(length, parity_system):
    """For any state, the expansion is the state projected on the symmetry.

    It agrees with the projections of :mod:`qalma.projections`.
    """
    system = parity_system(length)
    block = tuple(sorted(system.sites))
    rho, state = _random_state(system, block, seed=length)
    cases = [
        (dict(charges=("Sz",)), lambda x: project_conserved_quantity(x, "Sz")),
        (dict(charges=SPIN), project_su2),
        (dict(parities=("ParityX",)), lambda x: project_parity_like(x, "ParityX")),
        (dict(time_reversal=True), project_time_reversal),
    ]
    for options, projection in cases:
        expected = projection(state).to_qutip_operator().to_qutip(block).full()
        basis = invariant_operator_basis(system, block, **options)
        assert np.allclose(_expansion(basis, block, rho), expected, atol=1e-13)


# ----------------------------------------------------------------------
# Errors
# ----------------------------------------------------------------------


def test_errors():
    system = _chain(3)
    sites = sorted(system.sites)
    with pytest.raises(ValueError, match="no sites"):
        invariant_operator_basis(system, [])
    with pytest.raises(ValueError, match="repeated"):
        invariant_operator_basis(system, [sites[0], sites[0]])
    with pytest.raises(ValueError, match="not in the system"):
        invariant_operator_basis(system, ["nowhere"])
    with pytest.raises(ValueError, match="not a local operator"):
        invariant_operator_basis(system, sites, charges=("Nope",))
    with pytest.raises(ValueError, match="not a local operator"):
        invariant_operator_basis(system, sites, parities=("Nope",))
    with pytest.raises(ValueError, match="maximum"):
        invariant_operator_basis(system, sites, max_dimension=4)


def test_default_limit_of_the_dimension(monkeypatch):
    system = _chain(3)
    monkeypatch.setattr(settings, "MAXIMUM_INVARIANT_BLOCK_DIMENSION", 4)
    with pytest.raises(ValueError, match="maximum 4"):
        invariant_operator_basis(system, sorted(system.sites))


# ----------------------------------------------------------------------
# Detection of the conserved charges
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "options, expected",
    [
        (dict(J=0.7), SPIN),
        (dict(J=0.7, h=0.3), ("Sz",)),
        (dict(J=1.3, Jz=0.41), ("Sz",)),
    ],
)
def test_conserved_charges(options, expected):
    system = build_system("chain lattice", "spin", L=5, **options)
    hamiltonian = system.global_operator("Hamiltonian")
    assert conserved_charges(hamiltonian) == expected


def test_conserved_charges_skips_unknown_names_and_takes_states():
    system = build_system("chain lattice", "spin", L=4, J=0.7, h=0.3)
    hamiltonian = system.global_operator("Hamiltonian")
    assert conserved_charges(hamiltonian, ("Foo", "Sz", "Sx")) == ("Sz",)
    state = GibbsDensityOperator(hamiltonian, system=system)
    assert conserved_charges(state) == ("Sz",)
