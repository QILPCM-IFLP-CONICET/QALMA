"""``numfields`` must not cut a multiplet of modes of the same weight.

The integrated fields are the attractive modes of largest weight. If a multiplet
of modes of the same weight is cut, which of them are integrated depends on the
basis that the diagonalization of V returns, and the result is arbitrary.
"""

import warnings

import numpy as np
import pytest

from qalma.model import build_spin_chain
from qalma.spa import SPALattice

from .test_fully_connected import SPIN_HALF, xyz_model

# The grids of these tests are coarse on purpose (they test warnings, not values).
pytestmark = [
    pytest.mark.filterwarnings("ignore:The grid is coarser"),
    pytest.mark.filterwarnings("ignore:The modes that are not integrated"),
    pytest.mark.filterwarnings("ignore::qalma.spa.SPABreakdownWarning"),
]

BETA = 2.5
POINTS = 5
EYE = np.eye(2)


def dimer_ring(n_dimers: int, coupling: float = 1.0) -> SPALattice:
    """Heisenberg ring of ``2 * n_dimers`` spins, as a ring of dimers.

    The coupling inside each dimer is exact (in ``h0``); the bonds between
    dimers are in V. All its attractive modes (one per bond and component)
    have the same weight.
    """
    first = [np.kron(s, EYE) for s in SPIN_HALF]
    second = [np.kron(EYE, s) for s in SPIN_HALF]
    h0 = coupling * sum(a @ b for a, b in zip(first, second))
    coupling_matrix = np.zeros((6 * n_dimers, 6 * n_dimers))
    for dimer in range(n_dimers):
        other = (dimer + 1) % n_dimers
        for component in range(3):
            row, col = 6 * dimer + 3 + component, 6 * other + component
            coupling_matrix[row, col] = coupling_matrix[col, row] = -coupling
    return SPALattice([h0] * n_dimers, [first + second] * n_dimers, coupling_matrix)


def heisenberg_ring(n_sites: int) -> SPALattice:
    """Heisenberg ring: a multiplet of 3 (Neel) and a lower one of 6 modes."""
    system = build_spin_chain(n_sites, field=0.0)
    return SPALattice.from_operator(system.global_operator("Hamiltonian"))


def multiplet_warnings(caught):
    """Return the messages of the warnings about a cut multiplet."""
    return [str(w.message) for w in caught if "degenerate" in str(w.message)]


def count_multiplet_warnings(function, *args, **kwargs):
    """Run ``function`` and return the messages about a cut multiplet."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        function(*args, **kwargs)
    return multiplet_warnings(caught)


@pytest.mark.parametrize("numfields", [1, 2])
def test_cutting_the_multiplet_of_a_heisenberg_interaction_warns(numfields):
    """The three components of the interaction have the same weight."""
    model = xyz_model(8, v=(1.0, 1.0, 1.0))
    with pytest.warns(
        UserWarning, match=rf"`numfields={numfields}` integrates {numfields} of the 3"
    ) as record:
        model.log_partition(BETA, points=POINTS, numfields=numfields)
    message = str([w.message for w in record if "degenerate" in str(w.message)][0])
    # The multiplet is the largest one: the only option is to take all of it.
    assert "`numfields=3` (the whole multiplet)" in message
    assert "numfields=0" not in message


@pytest.mark.parametrize("numfields", [None, 3])
def test_integrating_the_whole_multiplet_does_not_warn(numfields):
    model = xyz_model(8, v=(1.0, 1.0, 1.0))
    assert not count_multiplet_warnings(
        model.log_partition, BETA, points=POINTS, numfields=numfields
    )


@pytest.mark.parametrize("numfields", [1, 2, 3])
def test_modes_of_different_weight_do_not_warn(numfields):
    model = xyz_model(8, v=(1.0, 0.5, 0.2))
    assert not count_multiplet_warnings(
        model.log_partition, BETA, points=POINTS, numfields=numfields
    )


def test_the_dimer_ring_has_a_multiplet_that_cannot_be_integrated_on_a_grid():
    """Nine modes of weight 1: the case that gave a wrong correlation."""
    model = dimer_ring(3)
    assert model.n_fields == 9
    assert np.allclose(model.weights[:9], model.weights[0])
    with pytest.warns(UserWarning, match="3 of the 9 attractive modes") as record:
        model.log_partition(BETA, points=POINTS, numfields=3)
    message = str([w.message for w in record if "degenerate" in str(w.message)][0])
    assert "use the Metropolis sampling" in message


def test_a_gap_in_the_weights_makes_the_choice_unambiguous():
    """In the ring of sites the three Neel modes are above the others."""
    model = heisenberg_ring(6)
    assert model._cut_multiplet(3) is None
    assert not count_multiplet_warnings(
        model.log_partition, BETA, points=POINTS, numfields=3
    )


def test_cutting_the_multiplet_of_the_neel_modes_warns():
    model = heisenberg_ring(6)
    with pytest.warns(UserWarning, match="2 of the 3 attractive modes"):
        model.log_partition(BETA, points=POINTS, numfields=2)


def test_the_suggestions_do_not_cut_the_multiplet():
    """Cutting the second multiplet: take all of it, or stop before it."""
    model = heisenberg_ring(6)
    assert model._cut_multiplet(4) == (3, 9)
    messages = count_multiplet_warnings(
        model.sample, BETA, steps=3, chains=2, burn=2, numfields=4
    )
    assert len(messages) == 1
    assert "1 of the 6 attractive modes" in messages[0]
    assert "`numfields=9` (the whole multiplet, more than 3 fields" in messages[0]
    assert "`numfields=3` (the modes of larger weight only)" in messages[0]
    for count in (3, 9):
        assert model._cut_multiplet(count) is None


@pytest.mark.parametrize(
    "call",
    [
        lambda model: model.saddle_log_partition(BETA, numfields=2),
        lambda model: model.sample(BETA, steps=3, chains=2, burn=2, numfields=2),
        lambda model: model.sampled_log_partition(
            BETA, points=3, n_direct=50, steps=3, chains=2, burn=2, numfields=2
        ),
    ],
    ids=["saddle_log_partition", "sample", "sampled_log_partition"],
)
def test_every_entry_point_that_takes_numfields_warns(call):
    model = xyz_model(8, v=(1.0, 1.0, 1.0))
    assert len(count_multiplet_warnings(call, model)) >= 1


def test_no_multiplet_is_cut_at_the_ends():
    model = xyz_model(8, v=(1.0, 1.0, 1.0))
    assert model._cut_multiplet(0) is None
    assert model._cut_multiplet(model.n_fields) is None
