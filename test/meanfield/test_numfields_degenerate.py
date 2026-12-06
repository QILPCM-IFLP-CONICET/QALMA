"""``numfields`` is extended to complete the degenerate multiplets of modes.

In a model with SU(2) symmetry the weights of the quadratic form around the
maximally mixed state come in multiplets (the three components of the spin,
and the momenta ``k`` and ``-k``). Keeping only ``numfields`` modes would split
a multiplet in an arbitrary way, which depends on the diagonalizer.
"""

import logging
from test.helper import SX_A, SX_B, SYSTEM, SZ_A

import numpy as np
import pytest

from qalma import build_spin_chain
from qalma.meanfield import variational, variational_quadratic_mfa
from qalma.meanfield.product_kernel import ProductStateKernel
from qalma.operators.quadratic import (
    QuadraticFormOperator,
    build_quadratic_form_from_operator,
)
from qalma.operators.quadratic.build import count_with_degenerate
from qalma.projections import n_body_projection

# ---------------------------------------------------------------------------
# count_with_degenerate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "values,count,expected",
    [
        ([-3.0, -2.0, -2.0, -2.0, -1.0], 1, 1),
        ([-3.0, -2.0, -2.0, -2.0, -1.0], 2, 4),
        ([-3.0, -2.0, -2.0, -2.0, -1.0], 3, 4),
        ([-3.0, -2.0, -2.0, -2.0, -1.0], 4, 4),
        ([-3.0, -2.0, -2.0, -2.0, -1.0], 5, 5),
        ([-3.0, -2.0, -2.0, -2.0, -1.0], 10, 10),
        ([-3.0, -2.0, -1.5], 2, 2),
        ([-3.0, -2.0, -2.0], 0, 0),
        ([-3.0, -2.0, -2.0], None, None),
        ([], 3, 3),
    ],
)
def test_count_with_degenerate(values, count, expected):
    assert count_with_degenerate(values, count) == expected


def test_count_with_degenerate_tolerates_round_off():
    """Weights that differ by round-off errors are degenerate."""
    values = [-3.0, -2.0, -2.0 * (1 + 1e-12), -2.0 * (1 - 1e-12), -1.0]
    assert count_with_degenerate(values, 2) == 4


def test_count_with_degenerate_separates_close_but_different_values():
    assert count_with_degenerate([-3.0, -2.0, -2.0 * (1 + 1e-4)], 2) == 2


# ---------------------------------------------------------------------------
# reduced_quadratic_form_operator
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "weights,num_terms,expected",
    [
        ((2.0, 1.0 + 1e-13, 1.0), 2, 3),
        ((2.0, 1.0, 1.0 + 1e-13), 2, 3),
        ((2.0, 1.0, 0.5), 2, 2),
        ((2.0, 2.0, 0.5), 1, 2),
        ((2.0, 1.0, 1.0), 3, 3),
    ],
)
def test_reduced_quadratic_form_keeps_degenerate_weights(weights, num_terms, expected):
    basis = (SX_A, SX_B, SZ_A)
    form = QuadraticFormOperator(basis, weights, SYSTEM, None, None)
    reduced = variational.reduced_quadratic_form_operator(form, num_terms)
    assert len(reduced.basis) == expected


# ---------------------------------------------------------------------------
# The generators of the two routes
# ---------------------------------------------------------------------------

CHAIN = build_spin_chain(6)
HEISENBERG = CHAIN.global_operator("Hamiltonian")


def _mixed_local_matrices():
    return [np.eye(dim) / dim for dim in CHAIN.dimensions.values()]


def _negative_weights():
    kernel = ProductStateKernel.from_operators(HEISENBERG, [], None)
    matrix, _, _ = kernel.quadratic_form(_mixed_local_matrices())
    weights = np.linalg.eigvalsh(matrix)
    return kernel, weights[weights < -1e-12]


def test_heisenberg_weights_form_multiplets():
    """Check the premise of the other tests: the lowest weight is a triplet."""
    _, weights = _negative_weights()
    assert np.sum(np.abs(weights - weights[0]) < 1e-9) == 3


@pytest.mark.parametrize("count", [1, 2, 3, 4, 5, 6, 9, 100])
def test_kernel_generators_complete_the_multiplets(count):
    kernel, weights = _negative_weights()
    generators, _ = kernel.reference_generators(_mixed_local_matrices(), count)
    expected = min(count_with_degenerate(list(weights), count), len(weights))
    assert len(generators) == expected
    assert len(generators) >= min(count, len(weights))
    # The multiplet of the lowest weight is complete even for ``count=1``.
    assert len(generators) >= 3


@pytest.mark.parametrize("count", [1, 2, 3])
def test_operator_route_completes_the_multiplets(count):
    projected = n_body_projection(HEISENBERG, n_max=2).hermitian_part()
    kwargs = {"isherm": True, "sort_fn": lambda x: x, "count": count}
    plain = build_quadratic_form_from_operator(projected, **kwargs)
    extended = build_quadratic_form_from_operator(
        projected, extend_degenerate=True, **kwargs
    )
    assert len(plain.basis) == count
    assert len(extended.basis) == max(count, 3)


def _generators_used(numfields, caplog):
    """Number of generators of the optimization, read from the log."""
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="qalma.meanfield.variational"):
        variational_quadratic_mfa(HEISENBERG, numfields=numfields)
    used = [
        int(rec.getMessage().split()[1])
        for rec in caplog.records
        if rec.getMessage().endswith("generators")
    ]
    assert len(used) == 1
    return used[0]


@pytest.mark.parametrize("numfields", [1, 2, 3, 4, 6, 12])
def test_both_routes_use_the_same_number_of_modes(numfields, caplog, monkeypatch):
    """The operator route does not truncate again the modes of a multiplet.

    The weights of the quadratic form are normalized with the norm of each
    generator, and then they are not degenerate inside a multiplet (the
    ``k`` and ``-k`` modes have different norms): the selection of the modes
    must be done with the weights of the quadratic form, as the route with
    arrays does.
    """
    arrays = _generators_used(numfields, caplog)
    monkeypatch.setattr(
        variational._ArrayBackend, "build", staticmethod(lambda *args, **kw: None)
    )
    operators = _generators_used(numfields, caplog)
    assert arrays == operators
    assert arrays >= min(numfields, 9)


def test_variational_mfa_uses_the_complete_multiplet(caplog):
    """With ``numfields=1`` the optimization has the three fields of the triplet."""
    with caplog.at_level(logging.INFO, logger="qalma.meanfield.variational"):
        variational_quadratic_mfa(HEISENBERG, numfields=1)
    messages = [rec.getMessage() for rec in caplog.records]
    assert "using 3 generators" in messages
