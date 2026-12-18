"""Tests of the SPA and the SPA+RPA of fully connected systems.

The reference values are exact: dense diagonalization of small systems, and
the decomposition in multiplets of total spin for N=40 spins 1/2.
"""

import warnings
from math import comb, log

import numpy as np
import pytest

from qalma.meanfield.spa import (
    SPABreakdownWarning,
    SPAResult,
    UniformSPAModel,
)

SX = np.array([[0, 1], [1, 0]]) / 2
SY = np.array([[0, -1j], [1j, 0]]) / 2
SZ = np.array([[1, 0], [0, -1]]) / 2
SPIN_HALF = [SX, SY, SZ]


def xyz_model(n_sites, v=(1.0, 0.5, 0.2), field=0.4):
    """Fully connected XYZ model in a field, H = b Sz - (1/N) sum_{i!=j} v S S."""
    return UniformSPAModel.from_pair_couplings(
        field * SZ, SPIN_HALF, np.diag(2 * np.asarray(v)), n_sites
    )


def spin_matrices(spin):
    """Return Sx, Sy, Sz of spin ``spin``."""
    levels = np.arange(spin, -spin - 1, -1)
    s_plus = np.zeros((len(levels), len(levels)), complex)
    for i in range(1, len(levels)):
        s_plus[i - 1, i] = np.sqrt(spin * (spin + 1) - levels[i] * (levels[i] + 1))
    return (
        (s_plus + s_plus.conj().T) / 2,
        (s_plus - s_plus.conj().T) / 2j,
        np.diag(levels).astype(complex),
    )


def exact_by_multiplets(n_sites, v, field, beta):
    """Exact ln Z of the XYZ model from the multiplets of total spin."""
    terms = []
    for twice in range(n_sites % 2, n_sites + 1, 2):
        k = (n_sites - twice) // 2
        multiplicity = comb(n_sites, k) - (comb(n_sites, k - 1) if k >= 1 else 0)
        sx, sy, sz = spin_matrices(twice / 2)
        ham = (
            field * sz
            - sum(v[i] * (s @ s) for i, s in enumerate((sx, sy, sz))) / n_sites
            + np.sum(v) / 4 * np.eye(len(sz))
        )
        energies = np.linalg.eigvalsh(ham)
        terms.append(
            log(multiplicity)
            - beta * energies[0]
            + np.log(np.exp(-beta * (energies - energies[0])).sum())
        )
    top = max(terms)
    return top + log(sum(np.exp(t - top) for t in terms))


def test_exact_reference_agrees_with_dense_diagonalization():
    """The multiplet decomposition is the same as the dense diagonalization."""
    model = xyz_model(8)
    beta = 1 / 0.2
    assert model.exact_log_partition(beta) == pytest.approx(
        exact_by_multiplets(8, (1.0, 0.5, 0.2), 0.4, beta), abs=1e-10
    )


def test_pair_couplings_build_the_hamiltonian_of_pairs():
    """The model is H = sum h0 - (1/2N) sum_{i != j} J O_i O_j, for any local dimension."""
    rng = np.random.default_rng(3)
    dim, n_sites = 3, 3
    raw = rng.normal(size=(2, dim, dim)) + 1j * rng.normal(size=(2, dim, dim))
    ops = [(r + r.conj().T) / 2 for r in raw]
    h0 = ops[0] @ ops[0] / 3 + 0.2 * ops[1]
    h0 = (h0 + h0.conj().T) / 2
    pair = np.array([[1.0, 0.3], [0.3, 0.7]])
    model = UniformSPAModel.from_pair_couplings(h0, ops, pair, n_sites)

    def site(op, i):
        mats = [np.eye(dim)] * n_sites
        mats[i] = op
        out = mats[0]
        for mat in mats[1:]:
            out = np.kron(out, mat)
        return out

    ham = sum(site(h0, i) for i in range(n_sites)).astype(complex)
    for i in range(n_sites):
        for j in range(n_sites):
            if i != j:
                for a in range(2):
                    for b in range(2):
                        ham = ham - pair[a, b] / (2 * n_sites) * (
                            site(ops[a], i) @ site(ops[b], j)
                        )
    energies = np.linalg.eigvalsh(ham)
    beta = 0.7
    expected = -beta * energies[0] + np.log(
        np.exp(-beta * (energies - energies[0])).sum()
    )
    assert model.exact_log_partition(beta) == pytest.approx(expected, abs=1e-9)


def test_input_validation():
    """Non Hermitian operators, repulsive modes and bad shapes are rejected."""
    with pytest.raises(ValueError, match="Hermitian"):
        UniformSPAModel(SZ, [np.array([[0, 1], [0, 0]])], np.eye(1), 4)
    with pytest.raises(ValueError, match="repulsive"):
        UniformSPAModel(SZ, [SX], np.array([[-1.0]]), 4)
    with pytest.raises(ValueError, match="symmetric"):
        UniformSPAModel(SZ, SPIN_HALF, np.eye(2), 4)
    with pytest.raises(ValueError, match="positive"):
        UniformSPAModel(SZ, [SX], np.eye(1), 0)


def test_null_modes_are_not_integrated():
    """A zero coupling has no static field: the integral is a delta at zero."""
    model = xyz_model(8, v=(1.0, 0.5, 0.0))
    assert model.n_fields == 2
    beta = 1 / 0.4
    exact = model.exact_log_partition(beta)
    assert abs(model.log_partition(beta).log_z - exact) < 0.03
    assert model.log_partition(beta, rpa=False).log_z < exact - 0.05


@pytest.mark.parametrize("temperature", [0.15, 0.4])
def test_cspa_is_accurate_and_spa_is_not(temperature):
    """The RPA factor recovers the quantum fluctuations that the SPA misses."""
    model = xyz_model(8)
    beta = 1 / temperature
    exact = model.exact_log_partition(beta)
    spa = model.log_partition(beta, rpa=False)
    cspa = model.log_partition(beta, rpa=True)
    assert isinstance(spa, SPAResult) and spa.method == "spa"
    assert cspa.method == "cspa" and cspa.n_points == 61**3
    assert exact - spa.log_z > 0.1
    assert abs(cspa.log_z - exact) < 0.03
    assert abs(cspa.log_z - exact) < abs(spa.log_z - exact) / 5


def test_energy_of_the_cspa():
    """The energy is the derivative of ln Z with respect to beta."""
    model = xyz_model(8)
    beta, step = 1 / 0.25, 1e-3 / 0.25
    exact = -(
        model.exact_log_partition(beta + step) - model.exact_log_partition(beta - step)
    ) / (2 * step)
    assert model.energy(beta) == pytest.approx(exact, abs=0.01)
    assert abs(model.energy(beta, rpa=False) - exact) > 0.05


def test_spin_one_with_two_operators():
    """A local space of dimension three, with two of the operators."""
    sx, _, sz = spin_matrices(1.0)
    model = UniformSPAModel.from_pair_couplings(
        0.5 * sz + 0.3 * (sz @ sz), [sx, sz], np.diag([1.0, 0.6]), 4
    )
    assert model.n_fields == 2
    for temperature in (0.2, 0.5):
        beta = 1 / temperature
        exact = model.exact_log_partition(beta)
        assert abs(model.log_partition(beta).log_z - exact) < 0.05
        assert model.log_partition(beta, rpa=False).log_z < exact - 0.05


def test_larger_system_against_the_multiplets():
    """N=40: the CSPA error is below 0.01 and the saddle point is close."""
    model = xyz_model(40)
    for temperature in (0.15, 0.3):
        beta = 1 / temperature
        exact = exact_by_multiplets(40, (1.0, 0.5, 0.2), 0.4, beta)
        cspa = model.log_partition(beta, points=81)
        assert abs(cspa.log_z - exact) < 0.01
        saddle = model.saddle_log_partition(beta)
        assert saddle.method == "saddle"
        assert abs(saddle.log_z - exact) < 0.15


def test_breakdown_of_the_rpa_uses_the_saddle_point():
    """Where the RPA fails in a region with weight, warn and use the saddle point."""
    model = xyz_model(6, v=(1.0, 0.9, 0.2))
    with pytest.warns(SPABreakdownWarning, match="saddle point"):
        result = model.log_partition(1 / 0.02, points=41)
    assert result.method == "saddle"
    assert result.breakdown_weight > 1e-3


def test_xxz_has_no_rpa_breakdown():
    """With a continuous symmetry the RPA is well defined and the quadrature is accurate."""
    for field in (0.0, 0.4):
        model = xyz_model(8, v=(1.0, 1.0, 0.2), field=field)
        beta = 1 / 0.1
        exact = model.exact_log_partition(beta)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cspa = model.log_partition(beta, points=81)
        assert cspa.method == "cspa" and cspa.breakdown_weight == 0
        assert abs(cspa.log_z - exact) < 0.03
        # The Goldstone mode is the whole correction: the SPA misses it.
        assert exact - model.log_partition(beta, rpa=False, points=81).log_z > 2


def test_singular_saddle_uses_the_quadrature():
    """The Laplace integral is not defined with a flat direction (XXZ): warn."""
    model = xyz_model(8, v=(1.0, 1.0, 0.2), field=0.0)
    beta = 1 / 0.2
    with pytest.warns(SPABreakdownWarning, match="flat direction"):
        result = model.saddle_log_partition(beta)
    assert result.method == "cspa"
    assert abs(result.log_z - model.exact_log_partition(beta)) < 0.03


def test_too_many_fields_for_a_grid():
    """Four attractive modes cannot be integrated on a grid."""
    ops = [SX, SY, SZ, np.eye(2) / 2]
    model = UniformSPAModel(SZ, ops, np.eye(4), 4)
    assert model.n_fields == 4
    with pytest.raises(NotImplementedError, match="grid"):
        model.log_partition(1.0)


def test_coarse_grid_warns():
    """A grid coarser than the width of the Gaussian is reported."""
    with pytest.warns(UserWarning, match="coarser"):
        xyz_model(8).log_partition(1 / 0.15, points=5)


def test_exact_reference_rejects_large_systems():
    """The dense reference is limited to small Hilbert spaces."""
    with pytest.raises(ValueError, match="dimension"):
        xyz_model(20).exact_log_partition(1.0)


def test_no_warning_in_the_stable_regime():
    """A stable case issues no warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        xyz_model(8).log_partition(1 / 0.4)


SPIN_ONE_Z = spin_matrices(1.0)[2]


def spin_one_model(n_sites=4):
    """Spin 1 with the eight operators of its algebra, all with an attractive coupling."""
    sx, sy, sz = spin_matrices(1.0)

    def anti(a, b):
        return a @ b + b @ a

    ops = [
        sx,
        sy,
        sz,
        sx @ sx - sy @ sy,
        anti(sx, sy),
        anti(sx, sz),
        anti(sy, sz),
        3 * sz @ sz - 2 * np.eye(3),
    ]
    weights = np.array([1.0, 0.8, 0.3, 0.5, 0.2, 0.1, 0.15, 0.25])
    return UniformSPAModel.from_pair_couplings(
        0.3 * sz + 0.2 * (sz @ sz), ops, np.diag(weights), n_sites
    )


def test_modes_are_sorted_by_decreasing_weight():
    """The first fields are the dominant ones."""
    assert list(xyz_model(8).weights) == pytest.approx([2.0, 1.0, 0.4])
    weights = spin_one_model().weights
    assert np.all(np.diff(weights) <= 0) and len(weights) == 8


@pytest.mark.parametrize("numfields", [1, 2])
def test_partial_integration_xyz(numfields):
    """Integrating the dominant fields and leaving the others at the saddle point."""
    model = xyz_model(8)
    for temperature in (0.15, 0.4):
        beta = 1 / temperature
        exact = model.exact_log_partition(beta)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cspa = model.log_partition(beta, numfields=numfields)
        assert abs(cspa.log_z - exact) < 0.03
    # The RPA factor is still the essential correction at low temperature.
    spa = model.log_partition(1 / 0.15, rpa=False, numfields=numfields)
    assert model.exact_log_partition(1 / 0.15) - spa.log_z > 0.5


def test_partial_integration_is_cheaper_in_points():
    """One integrated field needs a grid of ``points`` points."""
    result = xyz_model(8).log_partition(1 / 0.4, numfields=1, points=41)
    assert result.n_points == 41
    assert xyz_model(8).log_partition(1 / 0.4, numfields=2, points=21).n_points == 21**2


def test_all_fields_is_the_default():
    """``numfields`` equal to the number of modes is the full integral."""
    model = xyz_model(8)
    beta = 1 / 0.4
    assert model.log_partition(beta, numfields=3).log_z == pytest.approx(
        model.log_partition(beta).log_z, abs=1e-12
    )


def test_fields_at_the_saddle_point_are_self_consistent():
    """The fields that are not integrated satisfy x = v <Q>."""
    model = xyz_model(8)
    beta = 1 / 0.3
    dominant = np.array([[0.4], [0.1], [-0.3]])
    full, log_gauss, good = model._solve_rest(dominant, beta)
    assert good.all() and np.all(np.isfinite(log_gauss))
    mean, _ = model._rest_response(full, beta, 1)
    assert full[:, 1:] == pytest.approx(model.weights[1:] * mean, abs=1e-9)


def test_numfields_validation():
    """The number of fields must be positive and not larger than the modes."""
    model = xyz_model(8)
    for bad in (0, 4):
        with pytest.raises(ValueError, match="numfields"):
            model.log_partition(1.0, numfields=bad)


def test_spin_one_with_eight_modes():
    """More modes than the grid allows: the dominant ones are integrated."""
    model = spin_one_model()
    assert model.n_fields == 8
    with pytest.raises(NotImplementedError, match="numfields"):
        model.log_partition(1.0)
    beta = 1 / 1.5
    exact = model.exact_log_partition(beta)
    errors = []
    for numfields, points in ((1, 41), (2, 21)):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cspa = model.log_partition(beta, numfields=numfields, points=points)
        errors.append(abs(cspa.log_z - exact))
    assert errors[0] < 0.06 and errors[1] < 0.04
    assert errors[1] < errors[0]


OBSERVABLE_POINTS = 41


def test_thermodynamics_against_the_exact_values():
    """Energy, entropy and specific heat as derivatives of ln Z."""
    model = xyz_model(8)
    beta = 1 / 0.25
    result = model.thermodynamics(beta, points=OBSERVABLE_POINTS)
    energy = model.exact_energy(beta)
    assert result["energy"] == pytest.approx(energy, abs=0.01)
    entropy = model.exact_log_partition(beta) + beta * energy
    assert result["entropy"] == pytest.approx(entropy, abs=0.05)
    assert result["free_energy"] == pytest.approx(-result["log_z"] / beta)
    assert result["specific_heat"] > 0
    assert model.energy(beta, points=OBSERVABLE_POINTS) == pytest.approx(
        result["energy"], abs=2e-3
    )


@pytest.mark.parametrize("temperature", [0.15, 0.4])
def test_local_expectation_values(temperature):
    """<S^z> and <S^x> per site: the second vanishes by the parity of the model."""
    model = xyz_model(8)
    beta = 1 / temperature
    options = {"points": OBSERVABLE_POINTS}
    exact_z = model.exact_expectation({0: SZ}, beta)
    assert model.expectation(SZ, beta, **options) == pytest.approx(exact_z, abs=0.005)
    assert model.expectation(SX, beta, **options) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("temperature", [0.15, 0.4])
def test_pair_correlations(temperature):
    """The correlation of two different sites, for equal and different operators."""
    model = xyz_model(8)
    beta = 1 / temperature
    options = {"points": OBSERVABLE_POINTS}
    for first, second in ((0, 0), (1, 1), (2, 2), (0, 1)):
        exact = model.exact_expectation(
            {0: SPIN_HALF[first], 3: SPIN_HALF[second]}, beta
        )
        got = model.correlation(first, second, beta, **options)
        assert got == pytest.approx(exact, abs=0.003), (first, second)


def test_energy_is_the_sum_of_the_averages():
    """E = N <h0> - (N-1)/2 sum J <O O>: the derivatives are consistent."""
    model = xyz_model(8)
    beta = 1 / 0.25
    options = {"points": OBSERVABLE_POINTS}
    h0_bare = model._bare_h0  # pylint: disable=protected-access
    coupling = model._coupling  # pylint: disable=protected-access
    energy = model.n_sites * model.expectation(h0_bare, beta, **options)
    for a in range(3):
        for b in range(3):
            if coupling[a, b] != 0:
                energy -= (
                    (model.n_sites - 1)
                    / 2
                    * coupling[a, b]
                    * model.correlation(a, b, beta, **options)
                )
    assert energy == pytest.approx(
        model.thermodynamics(beta, points=OBSERVABLE_POINTS)["energy"], abs=3e-3
    )


def test_observables_with_integrated_dominant_field_only():
    """One integrated field (the rest at the saddle point) keeps the averages."""
    model = xyz_model(8)
    beta = 1 / 0.25
    exact = model.exact_expectation({0: SZ}, beta)
    got = model.expectation(SZ, beta, numfields=1, points=OBSERVABLE_POINTS)
    assert got == pytest.approx(exact, abs=0.01)


def test_observables_validation():
    """Indices, a single site and couplings that would become repulsive."""
    model = xyz_model(8)
    with pytest.raises(ValueError, match="indices"):
        model.correlation(0, 3, 1.0)
    with pytest.raises(ValueError, match="two sites"):
        xyz_model(1).correlation(0, 0, 1.0)
    # The z coupling is null: it cannot be perturbed to both signs.
    with pytest.raises(ValueError, match="repulsive"):
        xyz_model(8, v=(1.0, 0.5, 0.0)).correlation(2, 2, 1.0)
    with pytest.raises(ValueError, match="too large"):
        xyz_model(20).exact_expectation({0: SZ}, 1.0)


def within(estimate, error, target, floor=2e-3):
    """True if the estimate agrees with the target up to 4 errors."""
    return abs(estimate - target) < 4 * error + floor


def test_metropolis_against_quadrature():
    """The averages of the samples are those of the quadrature (same weight)."""
    model = xyz_model(8)
    beta = 1 / 0.25
    samples = model.sample(beta, steps=1500, chains=32, seed=7)
    assert 0.1 < samples.acceptance < 0.6
    assert samples.rhat < 1.1
    assert samples.breakdown == 0.0
    assert samples.x.shape == (32, 1500, 3)
    energy, error = model.sampled_energy(samples)
    assert within(energy, error, model.energy(beta, points=41))
    mean, error = model.sampled_expectation(samples, SZ)
    assert within(mean, error, model.expectation(SZ, beta, points=41))
    # The symmetry of the model makes <S^x> vanish.
    mean, error = model.sampled_expectation(samples, SX)
    assert within(mean, error, 0.0)


def test_metropolis_without_rpa_and_reproducible():
    """With ``rpa=False`` the SPA is sampled; the seed fixes the chains."""
    model = xyz_model(8)
    beta = 1 / 0.4
    first = model.sample(beta, steps=200, chains=8, burn=100, rpa=False, seed=3)
    second = model.sample(beta, steps=200, chains=8, burn=100, rpa=False, seed=3)
    assert np.array_equal(first.x, second.x)
    mean, error = model.sampled_expectation(first, SZ)
    reference = model.expectation(SZ, beta, rpa=False, points=41)
    assert within(mean, error, reference, floor=5e-3)


@pytest.mark.parametrize("numfields", [4, 8])
def test_metropolis_with_more_than_three_fields(numfields):
    """Spin 1 with eight operators: no limit of the grid, the average is close to the exact one."""
    model = spin_one_model(4)
    beta = 1 / 1.5
    exact = model.exact_expectation({0: SPIN_ONE_Z}, beta)
    samples = model.sample(
        beta, steps=250, chains=16, burn=250, numfields=numfields, seed=5
    )
    assert samples.x.shape[2] == numfields
    mean, error = model.sampled_expectation(samples, SPIN_ONE_Z)
    assert within(mean, error, exact, floor=0.02)


def test_metropolis_partial_fields_against_quadrature():
    """Two sampled fields, the rest at the saddle point: same as the quadrature."""
    model = spin_one_model(4)
    beta = 1 / 1.5
    samples = model.sample(beta, steps=400, chains=16, burn=300, numfields=2, seed=11)
    mean, error = model.sampled_expectation(samples, SPIN_ONE_Z)
    reference = model.expectation(SPIN_ONE_Z, beta, numfields=2, points=41)
    assert within(mean, error, reference)


def test_metropolis_validation_and_breakdown_warning():
    """Arguments, and the warning if the RPA is not valid in many samples."""
    model = xyz_model(8)
    with pytest.raises(ValueError, match="positive"):
        model.sample(1.0, steps=0)
    with pytest.raises(ValueError, match="numfields"):
        model.sample(1.0, numfields=4)
    samples = model.sample(1.0, steps=20, chains=4, burn=20, seed=0)
    samples.valid[:] = False
    with pytest.warns(SPABreakdownWarning, match="samples"):
        model.sampled_energy(samples)


def test_sampled_log_partition_direct_at_high_temperature():
    """Where the Gaussian measure overlaps with the weight no integration is needed."""
    model = xyz_model(8)
    result = model.sampled_log_partition(1.0, n_direct=20_000, seed=1)
    assert result.method == "sampled"
    assert result.n_points == 20_000
    quadrature = model.log_partition(1.0, points=41).log_z
    assert within(result.log_z, result.error, quadrature, floor=5e-3)
    assert 0 < result.error < 0.02


def test_sampled_log_partition_integrates_the_energy_at_low_temperature():
    """The direct estimate fails at low T: start at a higher T and integrate E."""
    model = xyz_model(8)
    beta = 1 / 0.15
    result = model.sampled_log_partition(beta, points=14, seed=2)
    assert result.n_points > 50_000
    quadrature = model.log_partition(beta, points=41).log_z
    assert within(result.log_z, result.error, quadrature, floor=0.04)
    # The explicit start gives the same within the errors.
    other = model.sampled_log_partition(beta, beta_start=1.0, points=14, seed=3)
    assert within(other.log_z, other.error, quadrature, floor=0.04)


def test_sampled_log_partition_with_saddle_point_fields():
    """Spin 1, two sampled fields: the quadrature with the same weight."""
    model = spin_one_model(4)
    beta = 1 / 1.5
    result = model.sampled_log_partition(beta, numfields=2, points=8, seed=4)
    quadrature = model.log_partition(beta, numfields=2, points=41).log_z
    assert within(result.log_z, result.error, quadrature, floor=0.03)


def test_sampled_log_partition_validation():
    """The start must be a higher temperature, with at least two points."""
    model = xyz_model(8)
    with pytest.raises(ValueError, match="beta_start"):
        model.sampled_log_partition(2.0, beta_start=3.0)
    with pytest.raises(ValueError, match="points"):
        model.sampled_log_partition(2.0, beta_start=1.0, points=1)
