"""``compute_variance`` for product states uses locality; it must agree with the direct formula."""

from typing import cast

import numpy as np
import pytest

from qalma.meanfield import compute_free_energy, variational_mfa
from qalma.meanfield.variational import compute_t_score, compute_variance
from qalma.model import build_system


def _direct_variance(sigma, k):
    f_hat = (k - (-sigma.logm())).simplify()
    mean_f, mean_fsq = cast(np.ndarray, sigma.expect([f_hat, f_hat**2]))
    return float(np.real(mean_fsq - mean_f**2))


CASES = [
    ("chain lattice", "spin", {"L": 8, "Jz": 1, "Gamma": 0.5}, 2.0),
    ("open chain lattice", "spin", {"L": 8, "Jz": 1, "Jxy": 0.5}, 4.0),
    (
        "nnn open chain lattice",
        "spin",
        {"L": 8, "Gamma": 0.0, "J": 1, "Jz0": 1, "Jxy0": 1, "Jz1": 0.5, "Jxy1": 0.5},
        6.0,
    ),
]


@pytest.mark.parametrize("geometry,model,params,beta", CASES)
def test_local_variance_matches_direct(geometry, model, params, beta):
    system = build_system(geometry, model, **params)
    k = beta * system.global_operator("Hamiltonian")
    sigma = variational_mfa(k, system=system, numfields=4, n_attempts=2, seed=1)
    assert compute_variance(sigma, k) == pytest.approx(
        _direct_variance(sigma, k), rel=1e-8, abs=1e-10
    )


def test_local_variance_is_extensive_and_fast():
    """The variance of the translation-invariant chain grows linearly with N."""
    values = {}
    for size in (32, 64):
        system = build_system("chain lattice", "spin", L=size, Jz=1, Gamma=0.5)
        k = 2.0 * system.global_operator("Hamiltonian")
        sigma = variational_mfa(k, system=system, numfields=6, seed=0)
        values[size] = compute_variance(sigma, k)
    assert values[64] == pytest.approx(2 * values[32], rel=1e-3)


@pytest.mark.parametrize("geometry,model,params,beta", CASES)
def test_t_score_uses_local_variance(geometry, model, params, beta):
    """The variance returned by ``compute_t_score`` is the direct one."""
    system = build_system(geometry, model, **params)
    k = beta * system.global_operator("Hamiltonian")
    sigma = variational_mfa(k, system=system, numfields=4, n_attempts=2, seed=1)
    _, f_mf, var_f = compute_t_score(sigma, k)
    assert var_f == pytest.approx(_direct_variance(sigma, k), rel=1e-8, abs=1e-10)
    assert f_mf == pytest.approx(compute_free_energy(sigma, k), rel=1e-8)
