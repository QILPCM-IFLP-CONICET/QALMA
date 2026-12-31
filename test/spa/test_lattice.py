"""Tests of the SPA and SPA+RPA of lattice models."""

import warnings

import numpy as np
import pytest

from qalma.model import build_spin_chain
from qalma.spa import SPABreakdownWarning, SPALattice

from .test_fully_connected import spin_matrices

pytestmark = pytest.mark.filterwarnings("ignore:The grid is coarser")

SX = np.array([[0, 1], [1, 0]]) / 2
SY = np.array([[0, -1j], [1j, 0]]) / 2
SZ = np.array([[1, 0], [0, -1]]) / 2
SPIN_HALF = [SX, SY, SZ]


def ring(n_sites=4, field=0.3):
    """Heisenberg ring of QALMA in a field along z."""
    system = build_spin_chain(n_sites, field=field)
    return SPALattice.from_operator(system.global_operator("Hamiltonian"))


def all_to_all(n_sites, v=(1.0, 0.5, 0.2), field=0.4):
    """The XYZ model with all the pairs coupled, as a lattice model.

    H = b Sz - (1/N) sum_{i != j} v S S, written with the matrix V of all the
    pairs (with the i = j terms in the local Hamiltonian).
    """
    j_matrix = np.diag(2 * np.asarray(v))
    block = np.kron(np.ones((n_sites, n_sites)), j_matrix) / n_sites
    local = sum(j_matrix[m, m] * SPIN_HALF[m] @ SPIN_HALF[m] for m in range(3)) / (
        2 * n_sites
    )
    h0 = [field * SZ + local] * n_sites
    return SPALattice(h0, [SPIN_HALF] * n_sites, block)


def test_operator_of_qalma_gives_the_same_hamiltonian():
    """The extraction of one and two body terms reproduces the spectrum."""
    system = build_spin_chain(4, field=0.3)
    hamiltonian = system.global_operator("Hamiltonian")
    model = SPALattice.from_operator(hamiltonian)
    energies = np.linalg.eigvalsh(hamiltonian.to_qutip().full())
    dense = np.linalg.eigvalsh(model._dense_hamiltonian()[0])  # pylint: disable=W0212
    assert dense == pytest.approx(energies, abs=1e-10)
    beta = 0.8
    shifted = -beta * (energies - energies[0])
    expected = -beta * energies[0] + np.log(np.exp(shifted).sum())
    assert model.exact_log_partition(beta) == pytest.approx(expected, abs=1e-10)
    assert model.n_sites == 4
    # Attractive and repulsive modes of the ring: the staggered and the uniform one.
    assert (model.n_fields, model.n_repulsive) == (3, 3)
    assert list(model.weights[:3]) == pytest.approx([1.0, 1.0, 1.0])


def test_fully_connected_constructor_is_the_explicit_matrix():
    """``SPALattice.fully_connected`` builds the matrix of all the pairs."""
    n_sites = 4
    explicit = all_to_all(n_sites)
    built = SPALattice.fully_connected(
        0.4 * SZ, SPIN_HALF, np.diag(2 * np.array([1.0, 0.5, 0.2])), n_sites
    )
    assert list(built.weights) == pytest.approx(list(explicit.weights))
    beta = 1 / 0.4
    assert built.exact_log_partition(beta) == pytest.approx(
        explicit.exact_log_partition(beta), abs=1e-9
    )
    for rpa in (False, True):
        got = built.log_partition(beta, rpa=rpa, points=21).log_z
        want = explicit.log_partition(beta, rpa=rpa, points=21).log_z
        assert got == pytest.approx(want, abs=1e-9)
    got = built.log_partition(beta, numfields=1, points=41).log_z
    want = explicit.log_partition(beta, numfields=1, points=41).log_z
    assert got == pytest.approx(want, abs=1e-9)


def test_ring_against_the_exact_value_and_the_rpa():
    """The CSPA is better than the SPA at moderate temperature."""
    model = ring(4, field=0.0)
    beta = 1.0
    exact = model.exact_log_partition(beta)
    cspa = model.log_partition(beta, points=15).log_z
    spa = model.log_partition(beta, rpa=False, points=15).log_z
    assert abs(cspa - exact) < 0.03
    assert abs(cspa - exact) < abs(spa - exact)


def test_more_fields_are_better():
    """Integrating more static fields by Monte Carlo approaches the exact value."""
    model = ring(4, field=0.0)
    beta = 1.0
    exact = model.exact_log_partition(beta)
    result = model.sampled_log_partition(
        beta, numfields=3, n_direct=20_000, steps=100, chains=16, burn=100, seed=3
    )
    grid = model.log_partition(beta, numfields=3, points=15).log_z
    assert abs(result.log_z - grid) < 4 * result.error + 0.02
    assert abs(result.log_z - exact) < 0.05


def test_observables_of_the_ring():
    """Averages and pair correlations against the exact ones, and the energy."""
    model = ring(4, field=0.5)
    beta = 1.0
    options = {"points": 13}
    assert model.expectation(SZ, beta, site=0, **options) == pytest.approx(
        model.exact_expectation({0: SZ}, beta), abs=0.01
    )
    # Translation invariance: the average over the sites is the same.
    assert model.expectation(SZ, beta, **options) == pytest.approx(
        model.expectation(SZ, beta, site=2, **options), abs=1e-6
    )
    assert model.expectation(SX, beta, site=1, **options) == pytest.approx(
        0.0, abs=1e-8
    )
    for first, second in ((0, 1), (0, 2)):
        for operator in (SZ, SX):
            exact = model.exact_expectation({first: operator, second: operator}, beta)
            got = model.correlation(first, operator, second, operator, beta, **options)
            assert got == pytest.approx(exact, abs=0.02)
    energy = model.thermodynamics(beta, **options)["energy"]
    # The energy of a ring of four sites has a larger error than ln Z.
    assert energy == pytest.approx(model.exact_energy(beta), abs=0.1)


def test_correlation_with_operators_outside_the_basis_is_rejected():
    """The operators must be in the span of the basis of their site."""
    model = ring(4)
    with pytest.raises(ValueError, match="span"):
        model.correlation(0, np.ones((3, 3)), 1, SZ, 1.0)
    with pytest.raises(ValueError, match="different"):
        model.correlation(1, SZ, 1, SZ, 1.0)
    with pytest.raises(ValueError, match="site"):
        model.expectation(SZ, 1.0, site=9)


def test_validation_of_the_arguments():
    """Shapes, Hermiticity and symmetry."""
    with pytest.raises(ValueError, match="list of operators"):
        SPALattice([SZ, SZ], [SPIN_HALF], np.zeros((3, 3)))
    with pytest.raises(ValueError, match="Hermitian"):
        SPALattice([SZ], [[np.array([[0, 1], [0, 0]])]], np.zeros((1, 1)))
    with pytest.raises(ValueError, match="symmetric"):
        SPALattice([SZ, SZ], [[SX], [SX]], np.array([[0.0, 1.0], [0.0, 0.0]]))


def test_site_without_operators_and_single_site():
    """A site with no coupled operator is a free site; a single site has no modes."""
    model = SPALattice([0.3 * SZ, 0.2 * SX], [[SX], []], np.zeros((1, 1)))
    beta = 2.0
    assert model.n_fields == 0
    assert model.log_partition(beta).log_z == pytest.approx(
        model.exact_log_partition(beta), abs=1e-10
    )


def test_breakdown_warning_of_the_lattice():
    """The warning of a mode that breaks down uses the same class."""
    assert issubclass(SPABreakdownWarning, UserWarning)


def test_rpa_factor_at_the_zero_modes_is_finite():
    """Without field the symmetric point has zero modes: the factor is finite."""
    model = ring(4, field=0.0)
    problems = model._local_problems(  # pylint: disable=W0212
        np.zeros((1, len(model.weights))), 1.0
    )
    log_c, valid = model._log_rpa(problems, 1.0)  # pylint: disable=W0212
    assert valid.all()
    assert np.isfinite(log_c).all()


def test_saddle_of_all_the_modes_is_the_rpa_of_the_gibbs_state():
    """With every mode at the saddle point, the SPA+RPA is the MF+RPA of the state."""
    from qalma.meanfield.rpa import RPAGibbsDensityOperator, rpa_free_energy

    system = build_spin_chain(6, field=0.5)
    hamiltonian = system.global_operator("Hamiltonian")
    model = SPALattice.from_operator(hamiltonian)
    beta = 1.0
    # pylint: disable=W0212
    rest, extra, stable = model._solve_rest(np.zeros((1, 0)), beta)
    problems = model._local_problems(rest, beta)
    log_c, valid = model._log_rpa(problems, beta)
    log_z = (
        -beta * (rest**2 / (2 * model.weights)).sum(axis=1)
        + extra
        - beta * model.constant
        + sum(
            (np.log(z) - beta * eps[..., 0]).sum(axis=1) for _, eps, _, _, z in problems
        )
        + log_c
    )
    assert stable.all() and valid.all()
    reference = -rpa_free_energy(RPAGibbsDensityOperator(beta * hamiltonian)).total
    assert log_z[0] == pytest.approx(reference, abs=1e-6)


def test_quadratic_form_with_a_constant_in_the_collective_operator():
    """A collective operator with an identity part gives the same Hamiltonian."""
    from qalma.operators.quadratic import QuadraticFormOperator

    system = build_spin_chain(3, field=0.0)
    site_a, site_b = list(system.dimensions)[:2]
    z_a = system.site_operator("Sz@" + site_a)
    z_b = system.site_operator("Sz@" + site_b)
    shifted = z_a + z_b + 0.7
    form = QuadraticFormOperator((shifted,), (-0.5,), system=system)
    model = SPALattice.from_quadratic_form(form)
    dense = form.to_qutip().full()
    energies = np.linalg.eigvalsh(dense)
    got = np.linalg.eigvalsh(model._dense_hamiltonian()[0])  # pylint: disable=W0212
    assert got == pytest.approx(energies, abs=1e-9)


def test_warning_when_the_modes_that_are_not_integrated_order():
    """Below the ordering temperature of the rest of the modes, it warns."""
    model = ring(8, field=0.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.log_partition(1.0, rpa=False, numfields=3, points=7)
    assert not [w for w in caught if "not integrated" in str(w.message)]
    with pytest.warns(UserWarning, match="not integrated are unstable"):
        model.log_partition(1 / 0.3, rpa=False, numfields=3, points=7)


def _mixed_spins(order):
    """Spins 1/2 and 1 coupled by their Sx, Sz (all with all), sites in ``order``."""
    spins = [0.5, 1.0, 0.5, 1.0, 0.5]
    h0, operators = [], []
    for index in order:
        matrices = spin_matrices(spins[index])
        h0.append(0.3 * matrices[2])
        operators.append([matrices[0], matrices[2]])
    size = 2 * len(order)
    coupling = 0.4 * np.ones((size, size))
    coupling[::2, ::2] *= 1.0
    return SPALattice(h0, operators, coupling / len(order))


@pytest.mark.filterwarnings("ignore:The grid is coarser")
def test_sites_of_different_dimension_do_not_depend_on_the_order():
    """The groups of sites with the same dimension are an implementation detail."""
    beta = 1.5
    reference = _mixed_spins([0, 1, 2, 3, 4])
    shuffled = _mixed_spins([3, 0, 4, 1, 2])
    for options in ({"points": 9}, {"points": 9, "rpa": False}, {"numfields": 1}):
        got = shuffled.log_partition(beta, **options).log_z
        want = reference.log_partition(beta, **options).log_z
        assert got == pytest.approx(want, abs=1e-9)
    assert reference.exact_log_partition(beta) == pytest.approx(
        shuffled.exact_log_partition(beta), abs=1e-9
    )


def _fully_connected_pair(couplings, n_sites=6, spins=0.5, ops=None):
    """The same fully connected model with and without the classes of sites."""
    matrices = spin_matrices(spins)
    ops = [matrices[0], matrices[1], matrices[2]] if ops is None else ops
    h0 = 0.4 * matrices[2]
    pair = np.diag(2 * np.asarray(couplings, dtype=float))
    return [
        SPALattice.fully_connected(h0, ops, pair, n_sites, equivalent_sites=equivalent)
        for equivalent in (True, False)
    ]


@pytest.mark.filterwarnings("ignore:The grid is coarser")
@pytest.mark.parametrize(
    "couplings, options",
    [
        ((1.0, 0.5, 0.2), {"points": 9}),
        ((1.0, 0.5, 0.2), {"points": 9, "rpa": False}),
        ((1.0, 0.5, 0.2), {"points": 21, "numfields": 1}),
        ((1.0, 0.5, 0.2), {"points": 11, "numfields": 2}),
        ((1.0, 0.5, -0.4), {"points": 11, "numfields": 2}),
        ((-0.6, 1.0, 0.5), {"points": 21, "numfields": 1}),
        ((-0.4, -0.8, -0.2), {"points": 5}),
    ],
)
def test_classes_of_sites_do_not_change_the_fully_connected_model(couplings, options):
    """Exactness of the reduction by classes: the same ln Z as with every site."""
    reduced, full = _fully_connected_pair(couplings)
    assert len(reduced._groups[0].sites) == 1  # pylint: disable=W0212
    assert len(full._groups[0].sites) == 6  # pylint: disable=W0212
    for beta in (1.0, 4.0):
        got = reduced.log_partition(beta, **options).log_z
        want = full.log_partition(beta, **options).log_z
        assert got == pytest.approx(want, abs=1e-9)


@pytest.mark.filterwarnings("ignore:The grid is coarser")
def test_classes_with_spin_one_and_observables():
    """Spin one with two operators: ln Z, energy, averages and correlations."""
    matrices = spin_matrices(1.0)
    ops = [matrices[0], matrices[2]]
    reduced = SPALattice.fully_connected(0.4 * matrices[2], ops, np.diag([2.0, 1.0]), 4)
    full = SPALattice.fully_connected(
        0.4 * matrices[2], ops, np.diag([2.0, 1.0]), 4, equivalent_sites=False
    )
    beta = 2.0
    options = {"points": 11}
    assert reduced.log_partition(beta, **options).log_z == pytest.approx(
        full.log_partition(beta, **options).log_z, abs=1e-9
    )
    assert reduced.energy(beta, **options) == pytest.approx(
        full.energy(beta, **options), abs=1e-6
    )
    assert reduced.expectation(matrices[2], beta, **options) == pytest.approx(
        full.expectation(matrices[2], beta, **options), abs=1e-6
    )
    assert reduced.correlation(
        0, matrices[0], 1, matrices[0], beta, **options
    ) == pytest.approx(
        full.correlation(0, matrices[0], 1, matrices[0], beta, **options), abs=1e-6
    )


def _two_kinds(equivalent):
    """Three spins 1/2 and two spins 1, coupled by blocks that depend on the kind."""
    kinds = [0, 0, 0, 1, 1]
    spins = {0: 0.5, 1: 1.0}
    blocks = {
        (0, 0): np.array([[1.0, 0.2], [0.2, 0.6]]),
        (0, 1): np.array([[0.3, 0.0], [0.1, 0.4]]),
        (1, 1): np.array([[0.8, 0.0], [0.0, 0.5]]),
    }
    h0, operators = [], []
    for kind in kinds:
        matrices = spin_matrices(spins[kind])
        h0.append(0.3 * matrices[2] + (0.1 * matrices[0] if kind else 0 * matrices[0]))
        operators.append([matrices[0], matrices[2]])
    n_sites = len(kinds)
    coupling = np.zeros((2 * n_sites, 2 * n_sites))
    for i, kind_i in enumerate(kinds):
        for j, kind_j in enumerate(kinds):
            block = (
                blocks[(kind_i, kind_j)]
                if (kind_i, kind_j) in blocks
                else blocks[(kind_j, kind_i)].T
            )
            coupling[2 * i : 2 * i + 2, 2 * j : 2 * j + 2] = block / n_sites
    return SPALattice(h0, operators, coupling, equivalent_sites=equivalent)


@pytest.mark.filterwarnings("ignore:The grid is coarser")
def test_two_classes_of_sites():
    """Two kinds of sites with different multiplicities (3 and 2)."""
    reduced, full = _two_kinds(True), _two_kinds(False)
    multiplicities = sorted(
        np.concatenate(
            [g.multiplicity for g in reduced._groups]
        )  # pylint: disable=W0212
    )
    assert multiplicities == [2.0, 3.0]
    assert reduced.n_fields == full.n_fields
    for beta, options in (
        (1.0, {"points": 7, "numfields": 3}),
        (3.0, {"points": 7, "rpa": False, "numfields": 2}),
        (3.0, {"points": 9, "numfields": 1}),
    ):
        got = reduced.log_partition(beta, **options).log_z
        want = full.log_partition(beta, **options).log_z
        assert got == pytest.approx(want, abs=1e-9)
    assert reduced.exact_log_partition(2.0) == pytest.approx(
        full.exact_log_partition(2.0), abs=1e-9
    )


def test_a_ring_has_no_equivalent_sites():
    """The rows of the coupling of the sites of a ring are all different."""
    system = build_spin_chain(5, field=0.3)
    model = SPALattice.from_operator(system.global_operator("Hamiltonian"))
    assert sum(len(g.sites) for g in model._groups) == 5  # pylint: disable=W0212
