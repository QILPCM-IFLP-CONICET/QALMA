"""Order of the sites: Jordan-Wigner strings and matrix product states."""

import itertools

import numpy as np
import pytest

from qalma import build_system
from qalma._site_order import natural_sort, optimal_order, order_cost
from qalma.io import load_operators, save_operators
from qalma.mps import MPSGSOperator

HUBBARD = dict(
    graph="open square lattice", model_name="fermion Hubbard", L=3, W=2, t=1, U=4
)
COLUMNS = ["1[0, 0]", "1[0, 1]", "1[1, 0]", "1[1, 1]", "1[2, 0]", "1[2, 1]"]


def test_natural_sort():
    """Numbers in the names are compared by their value."""
    names = ["1[10]", "1[2]", "1[-1]", "1[0, 10]", "1[0, 2]", "site-10", "site-2"]
    expected = ["1[-1]", "1[0, 2]", "1[0, 10]", "1[2]", "1[10]", "site-2", "site-10"]
    assert natural_sort(names) == expected


@pytest.mark.parametrize("seed", range(20))
def test_optimal_order_against_exhaustive_search(seed):
    """Never worse than the given order, and close to the best one."""
    rng = np.random.default_rng(seed)
    size = 6
    weights = np.triu(rng.random((size, size)) * (rng.random((size, size)) < 0.5), 1)
    weights = weights + weights.T
    order = optimal_order(weights)
    assert sorted(order) == list(range(size))
    cost = order_cost(weights, order)
    assert cost <= order_cost(weights, range(size)) + 1e-12
    best = min(order_cost(weights, p) for p in itertools.permutations(range(size)))
    assert cost <= 1.5 * best + 1e-12


def test_optimal_order_recovers_a_scattered_chain():
    """Long-range couplings between sites listed in a random order."""
    positions = np.random.default_rng(0).permutation(20)
    distance = np.abs(positions[:, None] - positions[None, :]).astype(float)
    weights = np.where(distance > 0, np.maximum(distance, 1) ** -3, 0.0)
    found = positions[optimal_order(weights)].tolist()
    assert found in (list(range(20)), list(range(19, -1, -1)))


def test_site_order_of_the_system():
    """``site_order`` fixes the order of the sites and of the MPS."""
    system = build_system(**HUBBARD, site_order=COLUMNS)
    assert list(system.sites) == [
        f"{node}:{spin}" for node in COLUMNS for spin in ("Nup", "Ndown")
    ]
    automatic = build_system(**HUBBARD, site_order="auto")
    assert list(automatic.sites) == list(system.sites)
    hamiltonian = system.global_operator("Hamiltonian")
    assert MPSGSOperator(hamiltonian).order == tuple(system.sites)

    block = frozenset(list(system.sites)[3:7])
    subsystem = system.subsystem(block)
    assert list(subsystem.sites) == list(system.sites)[3:7]
    assert system.union(subsystem) is system


@pytest.mark.parametrize("site_order", ["snake", ["1[0, 0]"], COLUMNS + COLUMNS[:1]])
def test_invalid_site_order(site_order):
    """Wrong values are rejected."""
    with pytest.raises(ValueError, match="site_order"):
        build_system(**HUBBARD, site_order=site_order)


def test_systems_with_different_fermion_order_do_not_mix():
    """Jordan-Wigner strings of different orders are not compatible."""
    lattice = build_system(**HUBBARD)
    columns = build_system(**HUBBARD, site_order=COLUMNS)
    assert lattice != columns
    with pytest.raises(ValueError, match="Jordan-Wigner"):
        _ = lattice.global_operator("Hamiltonian") + columns.global_operator(
            "Hamiltonian"
        )


def test_order_does_not_change_the_spectrum():
    """The order of the Jordan-Wigner strings is a change of basis."""
    energies = []
    for site_order in ("lattice", "auto"):
        system = build_system(**HUBBARD, site_order=site_order)
        state = MPSGSOperator(system.global_operator("Hamiltonian"), chi_max=64)
        energies.append(state.energy)
    assert energies[0] == pytest.approx(energies[1], abs=1e-6)


def test_default_order_is_natural():
    """Without ``site_order``, ``1[2]`` comes before ``1[10]``."""
    system = build_system("open chain lattice", "spin", L=12)
    state = MPSGSOperator(system.global_operator("Hamiltonian"))
    assert state.order == tuple(f"1[{i}]" for i in range(12))


def test_automatic_permutation():
    """``permutation='auto'`` follows the couplings of the Hamiltonian."""
    system = build_system("open square lattice", "spin", L=3, W=8, Jz=1, Jxy=1)
    hamiltonian = system.global_operator("Hamiltonian")
    order = MPSGSOperator(hamiltonian, permutation="auto").order
    # The chain runs along the short side of the lattice
    assert len({name.split()[1] for name in order[:3]}) == 1
    with pytest.raises(ValueError, match="permutation"):
        MPSGSOperator(hamiltonian, permutation="snake")


def test_order_is_stored(tmp_path):
    """The order of the system and of the MPS are recovered from HDF5."""
    system = build_system(**HUBBARD, site_order=COLUMNS)
    state = MPSGSOperator(system.global_operator("Hamiltonian"), chi_max=16)
    energy = state.energy
    filename = tmp_path / "state.h5"
    save_operators(filename, {"state": state})
    loaded = load_operators(filename)["state"]
    assert loaded.order == state.order
    assert list(loaded.system.sites) == list(system.sites)
    assert loaded.system == system
    assert loaded.system.spec["graph"].chain_order
    assert loaded.energy == pytest.approx(energy)


@pytest.mark.parametrize("site_order", ["lattice", COLUMNS])
def test_union_of_subsystems_keeps_the_order(site_order):
    """Subsystems are joined in the order they have in the system."""
    system = build_system(**HUBBARD, site_order=site_order)
    sites = list(system.sites)
    first = system.subsystem(frozenset(sites[:2]))
    second = system.subsystem(frozenset(sites[6:8]))
    for union in (first.union(second), second.union(first)):
        assert list(union.sites) == sites[:2] + sites[6:8]
        assert system.union(union) is system

    number = system.site_operator("n_up", "1[0, 0]")
    reduced = number.partial_trace(frozenset(sites[:2]))
    other = system.site_operator("n_up", "1[2, 1]")
    total = reduced + other.partial_trace(frozenset(sites[-2:]))
    combined = total + system.global_operator("Hamiltonian")
    assert combined.system is system
