r"""Averages of quadratic forms in product states, without expanding them.

For :math:`T = L + \sum_\alpha w_\alpha Q_\alpha^2`, with one-body operators
:math:`Q_\alpha=\sum_i q_{\alpha i}`, the average and the variance of
:math:`T` in a product state :math:`\sigma=\otimes_i\sigma_i` only involve
averages of one-site operators. Expanding the squares produces
:math:`O(M N^2)` products (and :math:`O(M^2 N^4)` of them for
:math:`T^2`), for :math:`M` modes on :math:`N` sites.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np

from qalma.operators.arithmetic import SumOperator
from qalma.operators.basic import LocalOperator, Operator
from qalma.operators.product import ProductOperator, ScalarOperator
from qalma.operators.quadratic import QuadraticFormOperator
from qalma.qutip_tools.tools import _to_array
from qalma.settings import QALMA_TOLERANCE

__all__ = ["quadratic_form_expect", "quadratic_form_variance"]


def _site_matrices(operator: Operator) -> Optional[Tuple[complex, Dict]]:
    """Write a one-body operator as ``constant + sum_i matrix_i``.

    Return ``None`` if some term is not a scalar or a one-site operator.
    """
    constant: complex = 0.0
    matrices: Dict = {}
    pending = [operator]
    while pending:
        term = pending.pop()
        if isinstance(term, SumOperator):
            pending.extend(term.terms)
            continue
        if isinstance(term, ScalarOperator):
            constant += term.prefactor
            continue
        if isinstance(term, LocalOperator):
            site, matrix = term.site, _to_array(term.operator)
        elif isinstance(term, ProductOperator) and len(term.site_factors) == 1:
            ((site, factor),) = term.site_factors.items()
            matrix = term.prefactor * _to_array(factor)
        else:
            return None
        matrices[site] = matrices[site] + matrix if site in matrices else matrix
    return constant, matrices


def _trace_product(rho: np.ndarray, matrix: np.ndarray) -> complex:
    """``Tr[rho matrix]``."""
    return complex(np.einsum("ij,ji->", rho, matrix))


def quadratic_form_expect(state, operator: QuadraticFormOperator) -> Optional[complex]:
    r"""Average of a quadratic form in a product state.

    Use :math:`\langle Q^2\rangle = \langle Q\rangle^2 +
    \sum_i (\langle q_i^2\rangle - \langle q_i\rangle^2)`.

    Parameters
    ----------
    state : ProductDensityOperator
        The product state.
    operator : QuadraticFormOperator
        The observable.

    Returns
    -------
    complex or None
        The average, or ``None`` if some generator is not a one-body operator.

    """
    rhos = state.site_factors
    result: complex = 0.0
    for weight, generator in zip(operator.weights, operator.basis):
        decomposition = _site_matrices(generator)
        if decomposition is None:
            return None
        mean = decomposition[0]
        fluctuation: complex = 0.0
        for site, matrix in decomposition[1].items():
            rho = _to_array(rhos[site])
            site_mean = _trace_product(rho, matrix)
            mean += site_mean
            fluctuation += _trace_product(rho, matrix @ matrix) - site_mean**2
        result += weight * (mean**2 + fluctuation)
    for term in (operator.linear_term, operator.offset):
        if term is not None:
            result += state.expect(term)
    return complex(result)


def quadratic_form_variance(state, operator: QuadraticFormOperator) -> Optional[float]:
    r"""Variance of a Hermitian quadratic form in a product state.

    With :math:`\delta q = q-\langle q\rangle`, the fluctuation of
    :math:`T` splits into one-site and two-site parts,

    .. math::

        T - \langle T\rangle = \sum_i \delta X_i
            + \sum_{i<j} 2\sum_\alpha w_\alpha
              \delta q_{\alpha i}\delta q_{\alpha j},
        \qquad
        X_i = l_i + \sum_\alpha w_\alpha
              \left(q_{\alpha i}^2
              + 2 (\langle Q_\alpha\rangle - \langle q_{\alpha i}\rangle)
                q_{\alpha i}\right),

    which are uncorrelated with each other. The second part only needs
    :math:`G^{(i)}_{\alpha\beta} =
    \langle\delta q_{\alpha i}\delta q_{\beta i}\rangle`, so the cost is
    linear in the number of sites.

    Parameters
    ----------
    state : ProductDensityOperator
        The product state.
    operator : QuadraticFormOperator
        The observable.

    Returns
    -------
    float or None
        The variance, or ``None`` if the formula does not apply (there is an
        ``offset``, the operator is not Hermitian, or a term is not one-body).

    """
    if operator.offset is not None and not operator.offset.is_zero:
        return None
    weights = np.array(operator.weights, dtype=complex)
    if np.any(np.abs(weights.imag) > QALMA_TOLERANCE):
        return None
    linear = operator.linear_term
    if linear is not None and not linear.isherm:
        return None
    weights = weights.real
    decompositions = [_site_matrices(generator) for generator in operator.basis]
    linear_part = (0.0, {}) if linear is None else _site_matrices(linear)
    parts = [part for part in decompositions if part is not None]
    if linear_part is None or len(parts) != len(decompositions):
        return None

    # Modes acting on each site
    modes_at: Dict = {site: [] for site in linear_part[1]}
    means: List[complex] = []
    for mode, (constant, matrices) in enumerate(parts):
        mean = constant
        for site, matrix in matrices.items():
            rho = _to_array(state.site_factors[site])
            site_mean = _trace_product(rho, matrix)
            mean += site_mean
            modes_at.setdefault(site, []).append((mode, matrix, site_mean))
        means.append(mean)

    num_modes = len(weights)
    covariance_sum = np.zeros((num_modes, num_modes), dtype=complex)
    covariance_squares = np.zeros((num_modes, num_modes), dtype=complex)
    variance: complex = 0.0
    for site, entries in modes_at.items():
        rho = _to_array(state.site_factors[site])
        dim = rho.shape[0]
        x_local = np.zeros((dim, dim), dtype=complex)
        if site in linear_part[1]:
            x_local += linear_part[1][site]
        if entries:
            modes = [mode for mode, _, _ in entries]
            stack = np.array([matrix for _, matrix, _ in entries], dtype=complex)
            site_means = np.array([site_mean for _, _, site_mean in entries])
            shift = np.array([means[mode] for mode in modes]) - site_means
            x_local += np.einsum("a,abc->bc", weights[modes], stack @ stack)
            x_local += np.einsum("a,abc->bc", 2 * weights[modes] * shift, stack)
            delta = stack - site_means[:, None, None] * np.eye(dim)
            covariance = np.einsum("ab,mbc,nca->mn", rho, delta, delta, optimize=True)
            block = np.ix_(modes, modes)
            covariance_sum[block] += covariance
            covariance_squares[block] += covariance**2
        delta_x = x_local - _trace_product(rho, x_local) * np.eye(dim)
        variance += _trace_product(rho, delta_x @ delta_x)

    pairs = covariance_sum**2 - covariance_squares
    variance += 2 * (weights @ pairs @ weights)
    return float(np.real(variance))
