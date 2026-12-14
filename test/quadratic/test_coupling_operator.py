"""Couplings stored as a matrix: ``global_operator(..., compact=True)``."""

import numpy as np
import pytest

from qalma import graph_from_alps_xml, model_from_alps_xml
from qalma.io import load_operators, save_operators
from qalma.meanfield import variational_mfa
from qalma.meanfield.rpa import RPAGibbsDensityOperator
from qalma.meanfield.variational import compute_t_score, compute_variance
from qalma.model import SystemDescriptor
from qalma.operators import CouplingOperator
from qalma.operators.coupling import CouplingBuilder
from qalma.operators.states import ProductDensityOperator

CASES = [
    ("dipolar spin", {"Jdip": 1.0, "h": 0.3}),
    ("coulomb boson Hubbard", {"Nmax": 2, "Vc": 0.4, "t": 0.2, "U": 1.0}),
    ("spin", {"Jz": 1.0, "Jxy": 0.5, "h": 0.2}),
]


def _operators(model, parms, size=4):
    system = SystemDescriptor(
        graph_from_alps_xml(name="open chain lattice", parms={"L": size, "a": 1}),
        model_from_alps_xml(name=model, parms=dict(parms)),
        dict(parms),
    )
    plain = system.global_operator("Hamiltonian")
    compact = system.global_operator("Hamiltonian", compact=True)
    return system, plain, compact


def _dense(system, operator):
    return operator.to_qutip(tuple(sorted(system.sites))).full()


def _product_state(system, seed=1):
    rng = np.random.default_rng(seed)
    local_states = {}
    for site, dim in system.dimensions.items():
        a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
        rho = a @ a.conj().T + 0.1 * np.eye(dim)
        local_states[site] = rho / np.trace(rho)
    return ProductDensityOperator(local_states, system=system)


def _coupling(operator):
    (coupling,) = [t for t in operator.terms if isinstance(t, CouplingOperator)]
    return coupling


@pytest.mark.parametrize("model,parms", CASES)
def test_same_operator(model, parms):
    system, plain, compact = _operators(model, parms)
    coupling = _coupling(compact)
    assert coupling.isherm
    assert np.allclose(_dense(system, plain), _dense(system, compact))
    for result, expected in (
        (compact * 0.5, plain * 0.5),
        (-compact, -plain),
        (compact * 1j, plain * 1j),
        (compact + compact, plain * 2),
        (compact * compact, plain * plain),
        (coupling - coupling * 1.0, plain * 0),
    ):
        assert np.allclose(_dense(system, result), _dense(system, expected))


@pytest.mark.parametrize("model,parms", CASES)
def test_product_state_averages(model, parms):
    system, plain, compact = _operators(model, parms)
    state = _product_state(system)
    assert np.isclose(state.expect(compact), state.expect(plain))
    assert np.isclose(compute_variance(state, compact), compute_variance(state, plain))


@pytest.mark.parametrize("model,parms", CASES[:2])
def test_mean_field_and_rpa(model, parms):
    _, plain, compact = _operators(model, parms)
    k, k_compact = plain * 0.4, compact * 0.4
    sigma = variational_mfa(k)
    sigma_compact = variational_mfa(k_compact)
    assert np.isclose(
        sigma_compact.variational_free_energy(k_compact),
        sigma.variational_free_energy(k),
    )
    assert np.allclose(compute_t_score(sigma, k_compact), compute_t_score(sigma, k))
    assert np.isclose(
        RPAGibbsDensityOperator(k_compact, meanfield=sigma).rpa_free_energy().total,
        RPAGibbsDensityOperator(k, meanfield=sigma).rpa_free_energy().total,
    )


@pytest.mark.parametrize("model,parms", CASES[:2])
def test_hdf5_round_trip(model, parms, tmp_path):
    system, plain, compact = _operators(model, parms)
    path = tmp_path / "coupling.h5"
    save_operators(path, {"H": compact}, mode="w")
    loaded = load_operators(path)["H"]
    assert isinstance(_coupling(loaded), CouplingOperator)
    order = tuple(sorted(system.sites))
    assert np.allclose(loaded.to_qutip(order).full(), _dense(system, plain))


def test_builder_checks_hermiticity():
    system, _, _ = _operators(*CASES[0], size=2)
    first, second = sorted(system.sites)
    matrix = np.zeros((4, 4), dtype=complex)
    matrix[0, 3] = 1.0
    builder = CouplingBuilder(system)
    builder.add(first, second, matrix)
    with pytest.raises(ValueError):
        builder.build()
    builder.add(first, second, matrix.T)
    coupling = builder.build()
    assert np.allclose(coupling.to_qutip((first, second)).full(), matrix + matrix.T)


@pytest.mark.parametrize("environment", ["isolated", "global"])
def test_rpa_partial_trace(environment):
    system, plain, compact = _operators(*CASES[0])
    k, k_compact = plain * 0.4, compact * 0.4
    sigma = variational_mfa(k)
    sites = frozenset(sorted(system.sites)[:2])
    results = [
        RPAGibbsDensityOperator(operator, meanfield=sigma, environment=environment)
        .partial_trace(sites)
        .to_qutip(tuple(sorted(sites)))
        .full()
        for operator in (k, k_compact)
    ]
    assert np.allclose(*results)
