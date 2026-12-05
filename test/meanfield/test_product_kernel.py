"""Tests of the vectorized free energy kernel of the variational mean field.

The kernel is checked against

* the evaluation through the operator algebra of qalma
  (:func:`~qalma.meanfield.variational.compute_free_energy`),
* a dense reference built with ``numpy`` only, for sites of different
  dimensions and blocks of three sites,
* finite differences, for the gradient and the Hessians.
"""

import numpy as np
import pytest
from scipy.linalg import expm, logm
from scipy.optimize import minimize

from qalma.meanfield.product_kernel import ProductStateKernel, UnsupportedOperatorError
from qalma.meanfield.rpa.utils import kubo_mori_susceptibility
from qalma.meanfield.variational import (
    compute_free_energy,
    reduced_quadratic_form_operator,
)
from qalma.model import build_system
from qalma.operators import OneBodyOperator, PauliSumOperator, TensorProductOperator
from qalma.operators.pauli import PauliStringOperator
from qalma.operators.quadratic import build_quadratic_form_from_operator
from qalma.operators.states.gibbs import GibbsProductDensityOperator
from qalma.projections import n_body_projection

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _chain(model_kwargs, beta):
    """Return a system and the generator ``beta * H``."""
    system = build_system("open chain lattice", "spin", a=1, **model_kwargs)
    return system, beta * system.global_operator("Hamiltonian")


def _generators(ham, numfields):
    """Generators and linear term, as in ``mf_quadratic_form_exponential``."""
    ham = ham.hermitian_part()
    projected = n_body_projection(ham, n_max=2, sigma=None).hermitian_part()
    form = build_quadratic_form_from_operator(
        projected, isherm=True, sigma_ref=None, sort_fn=lambda x: x, count=numfields
    )
    form = -reduced_quadratic_form_operator(-form, numfields)
    linear = form.linear_term
    linear = (linear.tidyup() or None) if linear else None
    return form.basis, linear


def _generic_free_energy(phi, ham, generators, linear):
    """Free energy computed with the operator algebra of qalma."""
    terms = tuple(coef * gen for coef, gen in zip(phi, generators))
    if linear is not None:
        terms = (linear,) + terms
    generator = OneBodyOperator(terms, ham.system).tidyup().simplify()
    state = GibbsProductDensityOperator(generator).to_product_state()
    return compute_free_energy(state, ham)


def _finite_difference_gradient(function, x, step=1e-6):
    grad = np.zeros_like(x)
    for a in range(len(x)):
        shift = np.zeros_like(x)
        shift[a] = step
        grad[a] = (function(x + shift) - function(x - shift)) / (2 * step)
    return grad


def _finite_difference_hessian(gradient, x, step=1e-5):
    hess = np.zeros((len(x), len(x)))
    for a in range(len(x)):
        shift = np.zeros_like(x)
        shift[a] = step
        hess[:, a] = (gradient(x + shift) - gradient(x - shift)) / (2 * step)
    return 0.5 * (hess + hess.T)


def _scaled_error(value, reference):
    return np.max(np.abs(value - reference)) / max(1.0, np.max(np.abs(reference)))


def _random_hermitian(rng, dim):
    matrix = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    return 0.5 * (matrix + matrix.conj().T)


def _embed(sites, tensor, dims):
    """Embed the tensor of a block in the full space (rows..., columns...)."""
    n_sites = len(dims)
    letters = "abcdefghijklmnopqrstuvwxy"
    rows, cols = letters[:n_sites], letters[n_sites : 2 * n_sites]
    block = "".join(rows[s] for s in sites) + "".join(cols[s] for s in sites)
    missing = [s for s in range(n_sites) if s not in sites]
    subscripts = ",".join([block] + [rows[s] + cols[s] for s in missing]) + "->"
    subscripts += rows + cols
    full = np.einsum(subscripts, tensor, *[np.eye(dims[s]) for s in missing])
    size = int(np.prod(dims))
    return full.reshape(size, size)


def _log_hermitian(matrix):
    evals, evecs = np.linalg.eigh(matrix)
    return (evecs * np.log(evals)) @ evecs.conj().T


def _dense_free_energy(phi, dims, blocks, constant, generators, linear):
    """Reference ``Tr[sigma (H + ln sigma)]`` with dense matrices."""
    size = int(np.prod(dims))
    ham = constant * np.eye(size, dtype=complex)
    for sites, tensor in blocks:
        ham = ham + _embed(sites, tensor, dims)
    ham = 0.5 * (ham + ham.conj().T)
    sigma = np.ones((1, 1), dtype=complex)
    log_sigma = np.zeros((size, size), dtype=complex)
    for site, dim in enumerate(dims):
        kmat = linear.get(site, np.zeros((dim, dim), dtype=complex)).copy()
        for coef, gen in zip(phi, generators):
            kmat = kmat + coef * gen.get(site, 0)
        rho = expm(-kmat)
        rho = rho / np.trace(rho)
        sigma = np.kron(sigma, rho)
        log_site = _log_hermitian(rho)
        log_sigma = log_sigma + _embed([site], log_site, dims)
    return float(np.real(np.trace(sigma @ (ham + log_sigma))))


def _random_mixed_problem(seed=0, unrestricted=False, n_fields=4):
    """Sites of dimension 2, 3, 2 with blocks of one, two and three sites."""
    rng = np.random.default_rng(seed)
    dims = [2, 3, 2]
    blocks = [
        ((0,), 0.4 * _random_hermitian(rng, 2)),
        ((1,), 0.4 * _random_hermitian(rng, 3)),
        ((0, 1), 0.5 * rng.normal(size=(2, 3, 2, 3))),
        ((1, 2), 0.5 * rng.normal(size=(3, 2, 3, 2))),
        # a non-Hermitian block, only its Hermitian part must be used
        (
            (2, 0),
            0.3 * (rng.normal(size=(2, 2, 2, 2)) + 1j * rng.normal(size=(2,) * 4)),
        ),
        ((0, 1, 2), 0.4 * rng.normal(size=(2, 3, 2, 2, 3, 2))),
    ]
    constant = 0.7
    if unrestricted:
        generators = []
        for site, dim in enumerate(dims):
            for _ in range(dim**2 - 1):
                generators.append({site: _random_hermitian(rng, dim)})
        # an independent random basis of the traceless operators of each site
        # is enough: the kernel only needs the span to be complete.
        linear = {}
    else:
        generators = [
            {site: _random_hermitian(rng, dim) for site, dim in enumerate(dims)}
            for _ in range(n_fields)
        ]
        linear = {0: 0.3 * _random_hermitian(rng, 2)}
    return dims, blocks, constant, generators, linear


# ---------------------------------------------------------------------------
# Free energy
# ---------------------------------------------------------------------------

MODELS = {
    "spin-1/2, transverse field": (
        {"L": 5, "Jz0": 1.0, "Jxy0": 0.5, "Gamma": 0.6},
        2.0,
    ),
    "spin-1/2, XXZ": ({"L": 6, "Jz0": 1.0, "Jxy0": 1.0, "Gamma": 0.0, "h": 0.2}, 3.0),
    "spin-1": ({"L": 4, "local_S": 1, "Jz0": 1.0, "Jxy0": 0.7, "Gamma": 0.2}, 1.5),
}


@pytest.mark.parametrize("name", list(MODELS))
def test_free_energy_matches_the_operator_algebra(name):
    """The kernel and the generic evaluation of the free energy agree."""
    model, beta = MODELS[name]
    _, ham = _chain(model, beta)
    ham = ham.hermitian_part()
    generators, linear = _generators(ham, 3)
    kernel = ProductStateKernel.from_operators(ham, generators, linear)
    rng = np.random.default_rng(1)
    for _ in range(3):
        phi = rng.uniform(-1, 1, len(generators))
        expected = _generic_free_energy(phi, ham, generators, linear)
        assert kernel.free_energy(phi) == pytest.approx(expected, abs=1e-10)


def test_free_energy_with_sites_outside_the_generators():
    """Sites that the generators do not reach are in the fully mixed state."""
    system, ham = _chain({"L": 4, "Jz0": 1.0, "Jxy0": 0.5, "Gamma": 0.3}, 2.0)
    first_site = system.site_operator(f"Sx@{list(system.sites)[0]}")
    generators = [first_site]
    kernel = ProductStateKernel.from_operators(ham, generators)
    phi = np.array([0.7])
    expected = _generic_free_energy(phi, ham, generators, None)
    assert kernel.free_energy(phi) == pytest.approx(expected, abs=1e-10)


def test_operator_types_and_constants():
    """Sums, products with prefactors, local operators and scalars."""
    system, _ = _chain({"L": 4, "Jz0": 1.0, "Jxy0": 1.0, "Gamma": 0.3}, 1.0)
    names = list(system.sites)
    sx = [system.site_operator(f"Sx@{name}") for name in names]
    sy = [system.site_operator(f"Sy@{name}") for name in names]
    sz = [system.site_operator(f"Sz@{name}") for name in names]
    ham = (
        2.0 * (sx[0] * sz[1])
        + 0.5 * (sy[1] * sy[2])
        - 0.3 * sz[3]
        + 1.5
        + 0.4 * (sx[2] * sx[3] * sz[0])
    )
    generators = [sz[0] + 0.5 * sz[1], sx[2] - sx[3]]
    kernel = ProductStateKernel.from_operators(ham, generators)
    phi = np.array([0.4, -0.7])
    expected = _generic_free_energy(phi, ham, generators, None)
    assert kernel.free_energy(phi) == pytest.approx(expected, abs=1e-10)


def test_free_energy_against_a_dense_reference():
    """Mixed dimensions, blocks of 1, 2 and 3 sites and non-Hermitian terms."""
    problem = _random_mixed_problem()
    dims, blocks, constant, generators, linear = problem
    kernel = ProductStateKernel(dims, blocks, constant, generators, linear)
    rng = np.random.default_rng(2)
    for _ in range(3):
        phi = rng.uniform(-1, 1, len(generators))
        expected = _dense_free_energy(phi, *problem)
        assert kernel.free_energy(phi) == pytest.approx(expected, abs=1e-10)


def test_local_states_are_normalized_and_ordered():
    """``local_states`` returns one density matrix per site, in order."""
    dims, blocks, constant, generators, linear = _random_mixed_problem()
    kernel = ProductStateKernel(dims, blocks, constant, generators, linear)
    states = kernel.local_states(np.array([0.3, -0.2, 0.5, 0.1]))
    assert [state.shape[0] for state in states] == dims
    for state in states:
        assert np.trace(state) == pytest.approx(1.0)
        assert np.allclose(state, state.conj().T)
        assert np.linalg.eigvalsh(state)[0] >= 0


def test_instances_do_not_share_state():
    """Interleaved evaluations of two kernels give their own results."""
    first = _random_mixed_problem(seed=0)
    second = _random_mixed_problem(seed=5, n_fields=2)
    kernel_a = ProductStateKernel(*first)
    kernel_b = ProductStateKernel(*second)
    phi_a, phi_b = np.array([0.2, 0.1, -0.3, 0.4]), np.array([0.5, -0.5])
    alone_a, alone_b = kernel_a.gradient(phi_a), kernel_b.gradient(phi_b)
    for _ in range(2):
        assert np.allclose(kernel_a.gradient(phi_a), alone_a)
        assert np.allclose(kernel_b.gradient(phi_b), alone_b)


# ---------------------------------------------------------------------------
# Derivatives
# ---------------------------------------------------------------------------


def test_gradient_matches_finite_differences():
    """The analytic gradient is the derivative of the free energy."""
    problem = _random_mixed_problem(seed=3)
    kernel = ProductStateKernel(*problem)
    rng = np.random.default_rng(4)
    for _ in range(3):
        phi = rng.uniform(-1, 1, 4)
        expected = _finite_difference_gradient(kernel.free_energy, phi)
        assert _scaled_error(kernel.gradient(phi), expected) < 1e-7


@pytest.mark.parametrize("name", ["spin-1/2, transverse field", "spin-1"])
def test_gradient_on_spin_chains(name):
    """The same check with the generators built by the variational routine."""
    model, beta = MODELS[name]
    _, ham = _chain(model, beta)
    ham = ham.hermitian_part()
    generators, linear = _generators(ham, 3)
    kernel = ProductStateKernel.from_operators(ham, generators, linear)
    phi = np.random.default_rng(5).uniform(-1, 1, len(generators))
    expected = _finite_difference_gradient(kernel.free_energy, phi)
    assert _scaled_error(kernel.gradient(phi), expected) < 1e-7


def test_hessian_matches_finite_differences_of_the_free_energy():
    """``hessian`` is the second derivative of the free energy."""
    problem = _random_mixed_problem(seed=6)
    kernel = ProductStateKernel(*problem)
    phi = np.random.default_rng(7).uniform(-1, 1, 4)
    hess = kernel.hessian(phi)
    assert np.allclose(hess, hess.T)
    expected = _finite_difference_hessian(
        lambda x: _finite_difference_gradient(kernel.free_energy, x, 1e-5), phi, 1e-4
    )
    assert _scaled_error(hess, expected) < 1e-4


def test_covariance_is_the_kubo_mori_covariance():
    """``covariance`` is the sum over the sites of the local susceptibilities."""
    dims, blocks, constant, generators, linear = _random_mixed_problem(seed=8)
    kernel = ProductStateKernel(dims, blocks, constant, generators, linear)
    phi = np.array([0.3, -0.6, 0.2, 0.5])
    states = kernel.local_states(phi)
    expected = np.zeros((len(generators), len(generators)))
    for site, dim in enumerate(dims):
        basis = [gen.get(site, np.zeros((dim, dim))) for gen in generators]
        expected += kubo_mori_susceptibility(states[site], basis)
    assert np.allclose(kernel.covariance(phi), expected, atol=1e-12)


def test_covariance_at_infinite_temperature():
    """With degenerate local states the covariance is the ordinary one."""
    dims, blocks, constant, generators, _ = _random_mixed_problem(seed=9)
    kernel = ProductStateKernel(dims, blocks, constant, generators)
    phi = np.zeros(len(generators))
    expected = np.zeros((len(generators), len(generators)))
    for site, dim in enumerate(dims):
        mats = [gen.get(site, np.zeros((dim, dim))) for gen in generators]
        for a, mat_a in enumerate(mats):
            for b, mat_b in enumerate(mats):
                expected[a, b] += (
                    np.trace(mat_a @ mat_b).real / dim
                    - np.trace(mat_a).real * np.trace(mat_b).real / dim**2
                )
    assert np.allclose(kernel.covariance(phi), expected, atol=1e-12)
    assert np.all(np.isfinite(kernel.gradient(phi)))


def test_gauss_newton_hessian_is_exact_for_the_unrestricted_family():
    """At a stationary point of the unrestricted family, G + W is the Hessian."""
    problem = _random_mixed_problem(seed=10, unrestricted=True)
    kernel = ProductStateKernel(*problem)
    n_params = 3 + 8 + 3
    start = 0.1 * np.random.default_rng(11).normal(size=n_params)
    result = minimize(
        kernel.free_energy,
        start,
        jac=kernel.gradient,
        hess=kernel.hessian,
        method="trust-exact",
        options={"gtol": 1e-10},
    )
    phi = result.x
    assert np.linalg.norm(kernel.gradient(phi)) < 1e-8
    assert kernel.residual_norm(phi) < 1e-6
    exact = kernel.hessian(phi)
    assert _scaled_error(kernel.gauss_newton_hessian(phi), exact) < 1e-6
    # A minimum: the Hessian is positive definite.
    assert np.linalg.eigvalsh(exact)[0] > 0


def test_gauss_newton_hessian_neglects_the_residual():
    """With few fields the residual does not vanish and G + W is approximate."""
    problem = _random_mixed_problem(seed=12)
    kernel = ProductStateKernel(*problem)
    phi = np.random.default_rng(13).uniform(-1, 1, 4)
    assert kernel.residual_norm(phi) > 1e-2
    exact = kernel.hessian(phi)
    approximate = kernel.gauss_newton_hessian(phi)
    assert np.allclose(approximate, approximate.T)
    assert _scaled_error(approximate, exact) > 1e-4


# ---------------------------------------------------------------------------
# Robustness and errors
# ---------------------------------------------------------------------------


def test_large_parameters_do_not_overflow():
    """Large gaps (almost pure states) give finite values and derivatives."""
    problem = _random_mixed_problem(seed=14)
    kernel = ProductStateKernel(*problem)
    phi = np.array([900.0, -700.0, 400.0, 1200.0])
    assert np.isfinite(kernel.free_energy(phi))
    assert np.all(np.isfinite(kernel.gradient(phi)))
    assert np.all(np.isfinite(kernel.gauss_newton_hessian(phi)))


def test_no_generators():
    """A family without parameters is the state of the linear term."""
    dims, blocks, constant, _, linear = _random_mixed_problem(seed=15)
    kernel = ProductStateKernel(dims, blocks, constant, [], linear)
    phi = np.zeros(0)
    expected = _dense_free_energy(phi, dims, blocks, constant, [], linear)
    assert kernel.free_energy(phi) == pytest.approx(expected, abs=1e-10)
    assert kernel.gradient(phi).shape == (0,)


def test_wrong_shapes_raise_value_error():
    """Inconsistent arrays are reported."""
    dims, blocks, constant, generators, linear = _random_mixed_problem()
    with pytest.raises(ValueError, match="shape"):
        ProductStateKernel(dims, [((0, 1), np.zeros((2, 2, 2, 2)))], 0.0, [])
    with pytest.raises(ValueError, match="Repeated"):
        ProductStateKernel(dims, [((0, 0), np.zeros((2, 2, 2, 2)))], 0.0, [])
    with pytest.raises(ValueError, match="dimension"):
        ProductStateKernel(dims, blocks, constant, [{0: np.zeros((3, 3))}])
    kernel = ProductStateKernel(dims, blocks, constant, generators, linear)
    with pytest.raises(ValueError, match="parameters"):
        kernel.free_energy(np.zeros(2))


def test_pauli_and_tensor_product_operators_are_flattened():
    """Pauli strings, Pauli sums and tensor products agree with dense algebra."""
    system = build_system("open chain lattice", "spin", a=1, L=4, Gamma=0.3)
    names = list(system.sites)

    def pauli(labels, coeff):
        return PauliStringOperator(labels, coeff, system)

    ham = (
        pauli({names[0]: "X", names[1]: "Z"}, 0.5)
        + pauli({names[1]: "Y", names[2]: "Y", names[3]: "X"}, -0.7)
        + pauli({names[2]: "Z"}, 0.3)
        + pauli({names[0]: "Z"}, 0.4)
    )
    assert isinstance(ham, PauliSumOperator)
    local = np.array([[0.2, 0.1j], [-0.1j, -0.4]])
    tensor = TensorProductOperator(
        pauli({names[0]: "X"}, 1.0).code, {names[2]: local}, 0.8, system
    )
    generators = [
        sum(
            (pauli({n: "Z"}, 1.0) for n in names[:2]),
            pauli({names[3]: "X"}, 0.5),
        ),
        sum(
            (pauli({n: "X"}, 1.0) for n in names[1:3]),
            pauli({names[0]: "Y"}, 0.2),
        ),
    ]
    phi = np.array([0.4, -0.3])
    generator = sum(
        (coeff * gen.to_qutip().full() for coeff, gen in zip(phi, generators)),
        np.zeros((16, 16), dtype=complex),
    )
    rho = expm(-generator)
    rho /= np.trace(rho)
    entropy_term = np.trace(rho @ logm(rho)).real
    for operator in (ham, tensor, ham + tensor):
        kernel = ProductStateKernel.from_operators(operator, generators)
        matrix = operator.to_qutip().full()
        expected = np.trace(rho @ matrix).real + entropy_term
        assert abs(kernel.free_energy(phi) - expected) < 1e-10


def test_unsupported_operators_are_reported():
    """Operators that the kernel cannot flatten raise a clear error."""
    system, ham = _chain({"L": 3, "Jz0": 1.0, "Jxy0": 1.0, "Gamma": 0.3}, 1.0)
    big = build_system("open chain lattice", "spin", a=1, L=7, Gamma=0.3)
    string = PauliStringOperator({name: "X" for name in big.sites}, 0.5, big)
    with pytest.raises(UnsupportedOperatorError, match="more than"):
        ProductStateKernel.from_operators(string, [])
    with pytest.raises(UnsupportedOperatorError, match="one-body"):
        ProductStateKernel.from_operators(ham, [ham])
