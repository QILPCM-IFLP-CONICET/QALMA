"""``compute_t_score`` with and without the exact free energy."""

import numpy as np
import pytest

from qalma import build_system
from qalma.meanfield import compute_t_score, variational_quadratic_mfa
from qalma.operators import ScalarOperator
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
    """With ``reference="exact"`` and no ``_f_exact``, it is ``-log Z``."""
    k = beta * HAM
    sigma = variational_quadratic_mfa(k)
    given = compute_t_score(sigma, k, _free_energy(k))
    default = compute_t_score(sigma, k, reference="exact")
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


def _dense_f_infinity(k):
    """Exact ``F[1/d] = Tr[k]/d - N log q`` from the dense matrix."""
    mat = k.to_qutip(SITES).full()
    return float(np.real(np.trace(mat))) / mat.shape[0] - len(SITES) * np.log(2)


@pytest.mark.parametrize("beta", [4.0, 6.0])
def test_default_reference_is_mixed_state(beta):
    """The default T-score is ``N Var / (F - F_inf)^2``; no exact needed."""
    k = beta * HAM
    sigma = variational_quadratic_mfa(k)
    tscore, f_mf, var_f = compute_t_score(sigma, k)
    delta = f_mf.real - _dense_f_infinity(k)
    assert delta < 0
    assert tscore == pytest.approx(len(SITES) * var_f.real / delta**2, rel=1e-8)


def test_t_score_is_invariant_under_constant_shift():
    k = 3.0 * HAM
    sigma = variational_quadratic_mfa(k)
    base = compute_t_score(sigma, k)[0]
    shifted = compute_t_score(sigma, k + ScalarOperator(5.0, SYSTEM))[0]
    assert shifted == pytest.approx(base, rel=1e-8)


def test_mixed_state_has_infinite_t_score():
    from qalma.operators.states import ProductDensityOperator

    mixed = ProductDensityOperator({}, system=SYSTEM)
    assert compute_t_score(mixed, 2.0 * HAM)[0] == float("inf")


def test_invalid_reference():
    sigma = GibbsProductDensityOperator(SZ_TOTAL)
    with pytest.raises(ValueError):
        compute_t_score(sigma, SZ_TOTAL, reference="other")
