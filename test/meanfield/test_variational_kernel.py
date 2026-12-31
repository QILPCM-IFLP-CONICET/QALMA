"""The variational mean field with the vectorized kernel.

``mf_quadratic_form_exponential`` minimizes the free energy with the analytic
derivatives of :class:`~qalma.meanfield.product_kernel.ProductStateKernel`.
These tests compare it with the generic evaluation through the operator
algebra (forced by making the kernel report an unsupported operator), starting
the optimizer from the same point.
"""

import logging
import warnings

import numpy as np
import pytest

from qalma.meanfield import variational
from qalma.meanfield.product_kernel import ProductStateKernel, UnsupportedOperatorError
from qalma.meanfield.variational import compute_free_energy, variational_quadratic_mfa
from qalma.model import build_system
from qalma.operators.states import ProductDensityOperator

CASES = {
    "transverse field": (
        "open chain lattice",
        {"L": 6, "Jz0": 1.0, "Jxy0": 0.0, "Gamma": 0.8},
        2.0,
        3,
    ),
    "XXZ with field": (
        "open chain lattice",
        {"L": 6, "Jz0": 1.0, "Jxy0": 1.0, "Gamma": 0.0, "h": 0.2},
        3.0,
        3,
    ),
    "J1-J2": (
        "nnn open chain lattice",
        {"L": 7, "Jz0": 1.0, "Jxy0": 1.0, "Jz1": 0.7, "Jxy1": 0.7, "Gamma": 0.0},
        3.0,
        4,
    ),
    "spin 1": (
        "open chain lattice",
        {"L": 4, "local_S": 1, "Jz0": 1.0, "Jxy0": 0.7, "Gamma": 0.2},
        2.0,
        3,
    ),
}


def _generator(name):
    geometry, parameters, beta, numfields = CASES[name]
    system = build_system(geometry, "spin", a=1, **parameters)
    return system, beta * system.global_operator("Hamiltonian"), numfields


_STEPS = 10
"""Self-consistent steps given to both routes of the equivalence test."""


def _start_at(monkeypatch, values):
    """Make the optimizer start from ``values`` (instead of random fields)."""
    values = np.asarray(values, dtype=float)
    monkeypatch.setattr(variational, "_random_sample", lambda n: values[:n])


def _force_generic_evaluation(monkeypatch):
    """Make the kernel report an unsupported operator."""

    def unsupported(*args, **kwargs):
        raise UnsupportedOperatorError("Forced by the test.")

    monkeypatch.setattr(ProductStateKernel, "from_operators", staticmethod(unsupported))


@pytest.mark.parametrize("name", list(CASES))
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_kernel_and_generic_evaluation_reach_the_same_free_energy(
    monkeypatch, name, seed
):
    """Same start, same minimum (the kernel route may be slightly lower).

    The self-consistent loop of the kernel takes damped steps with a
    refinement, so it can end slightly below the legacy loop of full steps,
    which stops at ``max_steps`` before converging. Both routes get the same
    budget of steps (``_STEPS``), so that the test compares the two
    implementations and not how far each one converges: with more steps the
    kernel keeps lowering the free energy where the legacy loop stops at its
    first increase.
    """
    system, ham, numfields = _generator(name)
    _start_at(monkeypatch, np.random.default_rng(seed).random(12))

    options = {"numfields": numfields, "max_self_consistent_steps": _STEPS}
    state_kernel = variational_quadratic_mfa(ham, **options)
    with monkeypatch.context() as patch:
        _force_generic_evaluation(patch)
        state_generic = variational_quadratic_mfa(ham, **options)

    free_energy = compute_free_energy(state_kernel, ham)
    # The J1-J2 chain is SU(2) symmetric: its quadratic form has degenerate
    # multiplets and ``numfields`` cuts one, so the choice of the modes is
    # arbitrary and each route may reach a slightly different minimum.
    tolerance = 5e-3 if name == "J1-J2" else 1e-4
    generic = compute_free_energy(state_generic, ham)
    assert free_energy <= generic + 1e-6
    assert free_energy == pytest.approx(generic, abs=tolerance)
    mixed = compute_free_energy(ProductDensityOperator({}, system=system), ham)
    assert free_energy < mixed - 1e-3


def test_the_kernel_is_used_and_receives_the_derivatives(monkeypatch):
    """The optimizer is given the analytic gradient of the kernel."""
    _, ham, numfields = _generator("transverse field")
    calls = {"free_energy": 0, "gradient": 0}
    free_energy, gradient = ProductStateKernel.free_energy, ProductStateKernel.gradient

    def counting_free_energy(self, phi):
        calls["free_energy"] += 1
        return free_energy(self, phi)

    def counting_gradient(self, phi):
        calls["gradient"] += 1
        return gradient(self, phi)

    monkeypatch.setattr(ProductStateKernel, "free_energy", counting_free_energy)
    monkeypatch.setattr(ProductStateKernel, "gradient", counting_gradient)
    variational_quadratic_mfa(ham, numfields=numfields)
    assert calls["free_energy"] > 0
    assert calls["gradient"] > 0


def test_unsupported_operators_use_the_generic_evaluation(monkeypatch, caplog):
    """If the kernel cannot represent the problem the result is the same.

    The transverse-field chain is used because its mean field has a well
    defined minimum. In the XXZ chain with a field, the start of this test is
    on a symmetric stationary point that is not a minimum: the free energy
    decreases slowly along a direction that breaks the symmetry, and in 500
    self-consistent steps the rounding errors are amplified by a factor that
    depends on the platform, so the two routes differ by 1e-3 on macOS and
    1e-7 on Linux.
    """
    system, ham, numfields = _generator("transverse field")
    _start_at(monkeypatch, [0.3, 0.6, 0.2])
    reference = compute_free_energy(
        variational_quadratic_mfa(ham, numfields=numfields), ham
    )
    _force_generic_evaluation(monkeypatch)
    with caplog.at_level(logging.INFO, logger="qalma.meanfield.variational"):
        state = variational_quadratic_mfa(ham, numfields=numfields)
    assert isinstance(state, ProductDensityOperator)
    assert any("generic evaluation" in record.getMessage() for record in caplog.records)
    assert compute_free_energy(state, ham) == pytest.approx(reference, abs=1e-8)


@pytest.mark.parametrize(
    "method",
    ["BFGS", "L-BFGS-B", "CG", "trust-exact", "Newton-CG", "Nelder-Mead", "Powell"],
)
def test_optimization_methods(monkeypatch, method):
    """Every scipy method receives only the derivatives that it can use."""
    _, ham, numfields = _generator("transverse field")
    _start_at(monkeypatch, [0.2, -0.5, 0.4])
    reference = compute_free_energy(
        variational_quadratic_mfa(ham, numfields=numfields), ham
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        state = variational_quadratic_mfa(ham, numfields=numfields, method=method)
    assert compute_free_energy(state, ham) == pytest.approx(reference, abs=1e-3)


def test_optimizer_callback_is_called(monkeypatch):
    """``callback_optimizer`` is still called on each iteration."""
    _, ham, numfields = _generator("transverse field")
    iterations = []
    variational_quadratic_mfa(
        ham,
        numfields=numfields,
        callback_optimizer=lambda phi: iterations.append(np.array(phi)),
    )
    assert len(iterations) > 0
