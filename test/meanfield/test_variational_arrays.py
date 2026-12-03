"""Array implementation of the self-consistent and variational mean-field loops.

The two-body projection of the Hamiltonian, its quadratic form, the
self-consistent loop and the free energy are computed with
:class:`~qalma.meanfield.product_kernel.ProductStateKernel`. These tests
compare each stage with the generic implementation through the operator
algebra, and check the result of the whole algorithm against bounds of the
free energy.
"""

import logging

import numpy as np
import pytest
import qutip
from scipy.optimize import minimize

from qalma.alpsmodels import model_from_alps_xml
from qalma.geometry import graph_from_alps_xml
from qalma.meanfield import variational
from qalma.meanfield.product_kernel import (
    ProductStateKernel,
    UnsupportedOperatorError,
    _hs_basis,
    _one_body_matrices,
)
from qalma.meanfield.variational import (
    compute_free_energy,
    self_consistent_mf,
    variational_quadratic_mfa,
)
from qalma.model import SystemDescriptor, build_system
from qalma.operators.quadratic import build_quadratic_form_from_operator
from qalma.operators.states import ProductDensityOperator
from qalma.projections import n_body_projection

LOGGER_NAME = "qalma.meanfield.variational"


def _chain(length=5, beta=1.5):
    system = build_system(
        "open chain lattice",
        "spin",
        L=length,
        a=1,
        Jz0=1.0,
        Jxy0=0.8,
        Gamma=0.4,
        h=0.5,
    )
    return system, (beta * system.global_operator("Hamiltonian")).simplify()


def _chiral(cells=2, beta=1.5):
    params = {
        "L": cells,
        "a": 1,
        "J0": 1.0,
        "J1": 1.0,
        "J2": 1.0,
        "J3": 1.0,
        "Wilson2": 1.0,
        "Wilson20": 1.0,
        "Wilson21": 1.0,
        "h": 0.3,
    }
    system = SystemDescriptor(
        graph_from_alps_xml(name="triangular strip open", parms=params),
        model_from_alps_xml(name="chiral spin"),
        params,
    )
    return system, (beta * system.global_operator("Hamiltonian")).simplify()


MODELS = {"chain": _chain, "chiral": _chiral}


def _random_state(system, seed):
    """A product state with generic (non commuting) local states."""
    rng = np.random.default_rng(seed)
    local = {}
    for name, dim in system.dimensions.items():
        mat = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
        rho = mat @ mat.conj().T + 0.1 * np.eye(dim)
        local[name] = qutip.Qobj(rho / np.trace(rho), dims=[[dim], [dim]])
    return ProductDensityOperator(local, system=system)


def _local_matrices(sigma, system):
    return [np.asarray(sigma.site_factors[name]) for name in system.sites]


def _force_generic(monkeypatch):
    def unsupported(*args, **kwargs):
        raise UnsupportedOperatorError("Forced by the test.")

    monkeypatch.setattr(ProductStateKernel, "from_operators", staticmethod(unsupported))


def _traceless(matrix):
    return matrix - np.trace(matrix) / matrix.shape[0] * np.eye(matrix.shape[0])


def _array_pairs(matrix, offsets, dims):
    """Tensors ``2 sum M E (x) E`` of the pairs of sites ``i < j``."""
    bases = {d: _hs_basis(d)[1:] for d in set(dims)}
    out = {}
    for i in range(len(dims)):
        for j in range(i + 1, len(dims)):
            block = matrix[offsets[i] : offsets[i + 1], offsets[j] : offsets[j + 1]]
            if np.abs(block).max() > 1e-12:
                out[(i, j)] = 2 * np.einsum(
                    "mn,mab,ncd->abcd", block, bases[dims[i]], bases[dims[j]]
                )
    return out


def _form_pairs(form, index, dimensions):
    """Tensors ``2 sum_a w_a Q_a,i (x) Q_a,j`` (traceless parts) of a quadratic form."""
    weights = np.real(np.array(form.weights))
    locals_ = [_one_body_matrices(q, index, dimensions) for q in form.basis]
    sites = len(index)
    out = {}
    for i in range(sites):
        for j in range(i + 1, sites):
            total = 0
            for weight, local in zip(weights, locals_):
                if i in local and j in local:
                    total = total + 2 * weight * np.einsum(
                        "ab,cd->abcd", _traceless(local[i]), _traceless(local[j])
                    )
            if not np.isscalar(total):
                out[(i, j)] = total
    return out, locals_


def _compare_with_the_operator_route(system, ham, reference, array_reference=None):
    """Largest differences between the arrays and the operator route."""
    names = list(system.sites)
    index = {name: pos for pos, name in enumerate(names)}
    dimensions = dict(system.dimensions)
    dims = [dimensions[name] for name in names]
    rhos = _local_matrices(array_reference or reference, system)
    kernel = ProductStateKernel.from_operators(ham, [], None)
    matrix, linear, offsets = kernel.quadratic_form(rhos)
    assert np.allclose(matrix, matrix.T)
    projected = n_body_projection(ham, n_max=2, sigma=reference).hermitian_part()
    form = build_quadratic_form_from_operator(
        projected, isherm=True, sigma_ref=reference, sort_fn=lambda x: x, count=None
    )
    pairs_q, _ = _form_pairs(form, index, dimensions)
    pairs_a = _array_pairs(matrix, offsets, dims)
    zero = 0
    diff_pairs = max(
        np.abs(pairs_a.get(key, zero) - pairs_q.get(key, zero)).max()
        for key in set(pairs_a) | set(pairs_q)
    )
    one_body = _one_body_matrices(form.linear_term, index, dimensions)
    bases = {d: _hs_basis(d)[1:] for d in set(dims)}
    diff_linear = 0.0
    for site, dim in enumerate(dims):
        mine = np.einsum(
            "m,mij->ij", linear[offsets[site] : offsets[site + 1]], bases[dim]
        )
        theirs = _traceless(one_body.get(site, np.zeros((dim, dim))))
        diff_linear = max(diff_linear, np.abs(mine - theirs).max())
    return diff_pairs, diff_linear, max(np.abs(v).max() for v in pairs_q.values())


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("seed", [0, 1])
def test_quadratic_form_is_the_two_body_projection(model, seed):
    """The arrays of ``quadratic_form`` are those of ``n_body_projection(H, 2, sigma)``.

    The pair tensors and the linear term agree with the quadratic form that
    :func:`build_quadratic_form_from_operator` extracts from the projection.
    """
    system, ham = MODELS[model](2) if model == "chiral" else MODELS[model](4)
    sigma = _random_state(system, seed)
    diff_pairs, diff_linear, scale = _compare_with_the_operator_route(
        system, ham, sigma
    )
    assert scale > 0.1
    assert diff_pairs < 1e-10
    assert diff_linear < 1e-10


@pytest.mark.parametrize("model", MODELS)
def test_quadratic_form_depends_on_the_reference_state(model):
    """Mutation check: the arrays of another state do not agree."""
    system, ham = MODELS[model](2) if model == "chiral" else MODELS[model](4)
    sigma, other = _random_state(system, 0), _random_state(system, 1)
    diff_pairs, diff_linear, _ = _compare_with_the_operator_route(
        system, ham, sigma, array_reference=other
    )
    # A two-body H has pair tensors that do not depend on the reference state.
    assert max(diff_pairs, diff_linear) > 1e-3
    assert diff_linear > 1e-3


@pytest.mark.parametrize("count", [3, 4])
def test_closed_multiplets_give_the_same_family_of_states(count):
    """If ``count`` does not cut a degenerate multiplet, the families coincide.

    The weights of this case are ``-0.65, -0.52, -0.52, -0.375, ...``: with
    three or four modes the degenerate pair is complete. The modes of each
    route can be rotated inside the pair, so the generators span the same
    space (of traceless operators) and reach the same optimal free energy,
    but they are not equal one by one.
    """
    system, ham = _chain(5)
    sigma = _random_state(system, 3)
    rhos = _local_matrices(sigma, system)
    names = list(system.sites)
    index = {name: pos for pos, name in enumerate(names)}
    dimensions = dict(system.dimensions)

    def flat(local):
        parts = []
        for pos, name in enumerate(names):
            dim = dimensions[name]
            matrix = _traceless(local.get(pos, np.zeros((dim, dim))))
            parts += [matrix.real.ravel(), matrix.imag.ravel()]
        return np.concatenate(parts)

    kernel = ProductStateKernel.from_operators(ham, [], None)
    gens_a, k0_a = kernel.reference_generators(rhos, count)
    projected = n_body_projection(ham, n_max=2, sigma=sigma).hermitian_part()
    form = build_quadratic_form_from_operator(
        projected, isherm=True, sigma_ref=sigma, sort_fn=lambda x: x, count=count
    )
    form = -variational.reduced_quadratic_form_operator(-form, count)
    gens_q = [_one_body_matrices(gen, index, dimensions) for gen in form.basis]
    assert len(gens_a) == len(gens_q) == count

    basis_a = np.linalg.qr(np.array([flat(g) for g in gens_a]).T)[0]
    basis_q = np.linalg.qr(np.array([flat(g) for g in gens_q]).T)[0]
    cosines = np.linalg.svd(basis_a.T @ basis_q, compute_uv=False)
    assert cosines.min() > 1 - 1e-8

    mine = kernel.with_generators(gens_a, k0_a)
    reference = ProductStateKernel.from_operators(
        ham, form.basis, form.linear_term.tidyup()
    )

    def best(kern):
        return min(
            minimize(
                kern.free_energy,
                np.random.default_rng(seed).uniform(-1, 1, count),
                jac=kern.gradient,
                method="BFGS",
            ).fun
            for seed in range(4)
        )

    assert best(mine) == pytest.approx(best(reference), abs=1e-7)


def test_generators_have_the_free_energy_and_gradient_of_the_operator_route():
    """At equal fields, both routes define the same family of states.

    Only the lowest mode is compared: it is non degenerate (the next
    weights form a degenerate pair, and which vector of the pair is kept
    depends on the diagonalizer, so it differs between platforms), so it is
    determined up to its sign.
    """
    system, ham = _chain(5)
    sigma = _random_state(system, 3)
    rhos = _local_matrices(sigma, system)
    names = list(system.sites)
    index = {name: pos for pos, name in enumerate(names)}
    dimensions = dict(system.dimensions)
    count = 1

    kernel = ProductStateKernel.from_operators(ham, [], None)
    gens_a, k0_a = kernel.reference_generators(rhos, count)
    projected = n_body_projection(ham, n_max=2, sigma=sigma).hermitian_part()
    form = build_quadratic_form_from_operator(
        projected, isherm=True, sigma_ref=sigma, sort_fn=lambda x: x, count=count
    )
    form = -variational.reduced_quadratic_form_operator(-form, count)
    k0_q = form.linear_term.tidyup()
    reference = ProductStateKernel.from_operators(ham, form.basis, k0_q)
    mine = kernel.with_generators(gens_a, k0_a)
    assert mine.n_generators == reference.n_generators == count

    matrices = [_one_body_matrices(gen, index, dimensions) for gen in form.basis]
    signs = np.ones(count)
    for a in range(count):
        overlap = sum(
            np.trace(gens_a[a][i] @ matrices[a][i]).real
            for i in gens_a[a]
            if i in matrices[a]
        )
        signs[a] = np.sign(overlap)
    phi = np.random.default_rng(0).uniform(-1, 1, count)
    assert mine.free_energy(phi * signs) == pytest.approx(
        reference.free_energy(phi), abs=1e-10
    )
    assert mine.gradient(phi * signs) * signs == pytest.approx(
        reference.gradient(phi), abs=1e-10
    )


@pytest.mark.parametrize("model", MODELS)
def test_free_energy_of_states_matches_the_operators(model):
    """``free_energy_of_states`` is ``compute_free_energy``."""
    system, ham = MODELS[model](2) if model == "chiral" else MODELS[model](5)
    sigma = _random_state(system, 5)
    kernel = ProductStateKernel.from_operators(ham, [], None)
    assert kernel.free_energy_of_states(
        _local_matrices(sigma, system)
    ) == pytest.approx(compute_free_energy(sigma, ham), abs=1e-10)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("max_steps", [1, 3, 10])
def test_self_consistent_loop_matches_the_operator_loop(monkeypatch, model, max_steps):
    """Same free energy and states as the loop through ``n_body_projection``."""
    system, ham = MODELS[model](2) if model == "chiral" else MODELS[model](5)
    seed_state = _random_state(system, 7)
    calls = {"array": [], "generic": []}

    sigma_a, f_a = self_consistent_mf(
        ham,
        seed_state,
        max_steps=max_steps,
        callback=lambda s, f, step: calls["array"].append((f, step)),
    )
    with monkeypatch.context() as patch:
        _force_generic(patch)
        sigma_g, f_g = self_consistent_mf(
            ham,
            seed_state,
            max_steps=max_steps,
            callback=lambda s, f, step: calls["generic"].append((f, step)),
        )
    assert f_a == pytest.approx(f_g, abs=1e-12)
    for name in system.sites:
        assert (
            np.abs(
                np.asarray(sigma_a.site_factors[name])
                - np.asarray(sigma_g.site_factors[name])
            ).max()
            < 1e-10
        )
    assert [step for _, step in calls["array"]] == [
        step for _, step in calls["generic"]
    ]
    assert np.allclose([f for f, _ in calls["array"]], [f for f, _ in calls["generic"]])


def test_self_consistent_loop_returns_the_given_state_if_it_is_optimal():
    """A state that cannot be improved is returned as the same object."""
    system, ham = _chain(4)
    sigma, _ = self_consistent_mf(ham, max_steps=200)
    again, _ = self_consistent_mf(ham, sigma, max_steps=5)
    assert again is sigma


def test_unsupported_hamiltonians_use_the_generic_loop(monkeypatch, caplog):
    """The fallback does not change the results."""
    system, ham = _chain(4)
    expected = self_consistent_mf(ham, max_steps=4)[1]
    _force_generic(monkeypatch)
    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        assert self_consistent_mf(ham, max_steps=4)[1] == pytest.approx(
            expected, abs=1e-12
        )
    assert "Forced by the test" in caplog.text


def _exact_free_energy(system, ham):
    values = np.linalg.eigvalsh(ham.to_qutip(tuple(system.sites)).full())
    return float(-np.log(np.sum(np.exp(-(values - values.min())))) + values.min())


def _start_at(monkeypatch, seed):
    values = np.random.default_rng(seed).random(16)
    monkeypatch.setattr(variational, "_random_sample", lambda n: values[:n])


@pytest.mark.parametrize("model,size", [("chain", 6), ("chain", 8), ("chiral", 2)])
@pytest.mark.parametrize("numfields", [1, 2, 4])
def test_free_energy_is_above_the_exact_one(monkeypatch, model, size, numfields):
    """The variational principle: ``F >= -ln Z`` for every product state."""
    system, ham = MODELS[model](size)
    _start_at(monkeypatch, numfields)
    sigma = variational_quadratic_mfa(ham, numfields=numfields)
    assert compute_free_energy(sigma, ham) >= _exact_free_energy(system, ham) - 1e-9


@pytest.mark.parametrize("size", [6, 8])
@pytest.mark.parametrize("numfields", [1, 2, 4])
def test_free_energy_is_not_above_the_self_consistent_one(monkeypatch, size, numfields):
    """Adding fields never makes the state worse than the plain mean field."""
    system, ham = _chain(size)
    _start_at(monkeypatch, 3)
    sigma = variational_quadratic_mfa(ham, numfields=numfields)
    sc, _ = self_consistent_mf(ham)
    assert compute_free_energy(sigma, ham) <= compute_free_energy(sc, ham) + 1e-9


@pytest.mark.parametrize("numfields", [1, 2, 4])
@pytest.mark.parametrize("seed", [0, 1])
def test_free_energy_is_not_worse_than_the_operator_route(monkeypatch, numfields, seed):
    """Regression: the arrays reach at least the free energy of the old route.

    The Hamiltonian has no degenerate multiplets, so the modes are the same.
    """
    system, ham = _chain(6)
    _start_at(monkeypatch, seed)
    new = compute_free_energy(variational_quadratic_mfa(ham, numfields=numfields), ham)
    with monkeypatch.context() as patch:
        _force_generic(patch)
        old = compute_free_energy(
            variational_quadratic_mfa(ham, numfields=numfields), ham
        )
    assert new <= old + 1e-6


def test_callbacks_are_called(monkeypatch):
    """Both callbacks of the variational loop are used by the array route."""
    system, ham = _chain(4)
    optimizer, sc_steps = [], []
    variational_quadratic_mfa(
        ham,
        numfields=2,
        callback_optimizer=lambda x: optimizer.append(x),
        callback_self_consistent_step=lambda s, f, step: sc_steps.append(step),
    )
    assert optimizer
    assert sc_steps[0] == 0


def test_mixed_state_is_returned_for_a_constant_hamiltonian():
    """No fields and no linear term: the maximally mixed state."""
    system = build_system("open chain lattice", "spin", L=3, a=1, Jz0=0.0, Jxy0=0.0)
    ham = (system.global_operator("Hamiltonian") + 1.0).simplify()
    sigma = variational_quadratic_mfa(ham, numfields=2)
    for name in system.sites:
        assert (
            np.abs(np.asarray(sigma.site_factors[name]) - np.eye(2) / 2).max() < 1e-12
        )


@pytest.mark.parametrize("numfields", [1, 2, 4])
def test_chiral_model_improves_on_the_mixed_state(monkeypatch, numfields):
    """The mean field of the chiral model is better than the mixed state.

    A full self-consistent step from the mixed state raises the free energy
    (it overshoots), so the undamped loop stops there. The damped one reaches
    the minimum, ``F = -4.2345``, which is also the best product state found
    with unrestricted local generators.
    """
    system, ham = _chiral(3)
    _start_at(monkeypatch, 0)
    mixed = compute_free_energy(ProductDensityOperator({}, system=system), ham)
    sigma = variational_quadratic_mfa(ham, numfields=numfields)
    assert compute_free_energy(sigma, ham) == pytest.approx(-4.234457, abs=1e-5)
    assert compute_free_energy(sigma, ham) < mixed - 0.07


@pytest.mark.parametrize("numfields", [1, 2, 4])
def test_the_undamped_route_is_not_worse_than_the_mixed_state(monkeypatch, numfields):
    """The operator route has no damping, but it is not worse than the mixed state.

    A candidate is accepted only if it improves on the reference state, which
    is the mixed state if there is no other.
    """
    system, ham = _chiral(3)
    _start_at(monkeypatch, 0)
    mixed = compute_free_energy(ProductDensityOperator({}, system=system), ham)
    _force_generic(monkeypatch)
    sigma = variational_quadratic_mfa(ham, numfields=numfields)
    assert compute_free_energy(sigma, ham) <= mixed + 1e-12


def test_the_damped_loop_decreases_the_free_energy_at_every_step():
    """The free energy decreases monotonically, also where a full step does not."""
    system, ham = _chiral(3)
    values = []
    sigma, free_energy = self_consistent_mf(
        ham, max_steps=300, callback=lambda s, f, step: values.append(f)
    )
    assert len(values) > 2
    assert all(b <= a + 1e-12 for a, b in zip(values, values[1:]))
    assert free_energy == pytest.approx(-4.234457, abs=1e-5)


def test_a_full_step_from_the_mixed_state_raises_the_free_energy():
    """The reason of the damping: the full self-consistent step overshoots."""
    system, ham = _chiral(3)
    kernel = ProductStateKernel.from_operators(ham, [], None)
    mixed = [np.eye(d, dtype=complex) / d for d in kernel._dims]
    full = kernel.self_consistent_update(mixed)
    assert kernel.free_energy_of_states(full) > kernel.free_energy_of_states(mixed)
    rhos, _, alpha, slope = kernel.self_consistent_search(mixed)
    assert alpha < 1.0
    assert slope < 0
    assert kernel.free_energy_of_states(rhos) < kernel.free_energy_of_states(mixed)


@pytest.mark.parametrize("model", MODELS)
def test_slope_of_the_search_is_the_derivative_of_the_free_energy(model):
    """``slope`` is ``dF/d alpha`` at ``alpha = 0``, and the step satisfies Armijo."""
    system, ham = MODELS[model](2) if model == "chiral" else MODELS[model](5)
    sigma = _random_state(system, 11)
    rhos = _local_matrices(sigma, system)
    kernel = ProductStateKernel.from_operators(ham, [], None)
    f0 = kernel.free_energy_of_states(rhos)
    step = 1e-6
    new, _, alpha, slope = kernel.self_consistent_search(rhos, alpha=step)
    assert alpha == step
    assert slope < 0
    derivative = (kernel.free_energy_of_states(new) - f0) / step
    assert derivative == pytest.approx(slope, rel=1e-4)
    # with a large first step, the accepted one satisfies the condition
    new, _, alpha, slope = kernel.self_consistent_search(rhos)
    assert kernel.free_energy_of_states(new) <= f0 + 1e-4 * alpha * slope


def test_the_step_is_full_when_it_decreases_the_free_energy():
    """On a chain the full step is accepted, as in the undamped loop."""
    system, ham = _chain(6)
    kernel = ProductStateKernel.from_operators(ham, [], None)
    mixed = [np.eye(d, dtype=complex) / d for d in kernel._dims]
    new, _, alpha, _ = kernel.self_consistent_search(mixed)
    assert alpha == 1.0
    full = kernel.self_consistent_update(mixed)
    assert all(np.abs(a - b).max() < 1e-12 for a, b in zip(new, full))


def test_the_search_does_not_move_a_stationary_state():
    """At the fixed point the state is not changed."""
    system, ham = _chain(4)
    sigma, _ = self_consistent_mf(ham, max_steps=500)
    kernel = ProductStateKernel.from_operators(ham, [], None)
    rhos = _local_matrices(sigma, system)
    new, _, _, slope = kernel.self_consistent_search(rhos)
    # The loop stops when F changes by less than 1e-14, which is a state
    # error of about 1e-7 (F is quadratic around the minimum).
    assert abs(slope) < 1e-12
    assert all(np.abs(a - b).max() < 1e-6 for a, b in zip(new, rhos))
