"""``compute_t_score`` with and without the exact free energy."""

import numpy as np
import pytest

from qalma import build_system
from qalma.meanfield import compute_t_score, variational_quadratic_mfa
from qalma.operators.states import GibbsProductDensityOperator

SYSTEM = build_system("chain lattice", "spin", L=4)
HAM = SYSTEM.global_operator("Hamiltonian")
SZ_TOTAL = SYSTEM.global_operator("Sz")
SITES = tuple(sorted(SYSTEM.sites))


def _free_energy(k):
    """Exact ``-log Tr[exp(-k)]``, from the dense matrix."""
    eigenvalues = k.to_qutip(SITES).eigenenergies()
    return -float(np.log(np.exp(-eigenvalues).sum()))


@pytest.mark.parametrize("beta", [0.3, 1.0, 2.0])
def test_default_exact_free_energy(beta):
    """If ``_f_exact`` is not given, it is ``-log Z``, as expected when given."""
    k = beta * HAM
    sigma = variational_quadratic_mfa(k)
    given = compute_t_score(sigma, k, _free_energy(k))
    default = compute_t_score(sigma, k)
    assert given[0].real > 0
    assert default[0] == pytest.approx(given[0])
    assert default[1] == pytest.approx(given[1])
    assert default[2] == pytest.approx(given[2])
    # the variational free energy is never below the exact one
    assert default[1].real >= _free_energy(k) - 1e-9


def test_exact_state_has_zero_t_score():
    """For a generator of one body the product state is exact."""
    sigma = GibbsProductDensityOperator(SZ_TOTAL)
    assert compute_t_score(sigma, SZ_TOTAL)[0] == 0.0
    assert compute_t_score(sigma, SZ_TOTAL, _free_energy(SZ_TOTAL))[0] == 0.0
