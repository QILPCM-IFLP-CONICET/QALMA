r"""
Maximum-entropy tomography.

Given Hermitian operators :math:`O_a` and their expectation values
:math:`m_a`, the state of maximum entropy that reproduces them is

.. math::

    \rho = \frac{1}{Z} \exp\Big(-\sum_a \lambda_a O_a\Big),
    \qquad \mathrm{Tr}(\rho\, O_a) = m_a ,

the exponential of a linear combination of the operators (Jaynes). The
multipliers :math:`\lambda_a` minimize the convex function

.. math::

    \Phi(\lambda) = \ln Z(\lambda) + \sum_a \lambda_a m_a ,

whose gradient is :math:`m_a - \langle O_a\rangle_\lambda` and whose Hessian is
the Kubo-Mori covariance matrix of the operators in the state
:math:`\rho(\lambda)`,

.. math::

    G_{ab} = \int_0^1 \mathrm{Tr}\big(\rho^{s} O_a \rho^{1-s} O_b\big) ds
             - \langle O_a\rangle \langle O_b\rangle ,

which is the metric of the geometry of the Max-Ent projections. The function
:func:`maxent_tomography` solves this problem with the Newton method and a line
search.

Example: the state of a spin 1/2 with :math:`\langle S^z\rangle = 1/4`, that
is, :math:`\rho \propto e^{-\lambda S^z}` with :math:`\lambda = -\ln 3`.

>>> from qalma.model import build_spin_chain
>>> from qalma.tomography import maxent_tomography
>>> system = build_spin_chain(2)
>>> site = sorted(system.sites)[0]
>>> result = maxent_tomography([system.site_operator("Sz", site)], [0.25], system)
>>> result.converged
True
>>> round(float(result.multipliers[0]), 6)
-1.098612

The implementation is dense: the operators are written as matrices over the
sites where any of them acts (or over ``sites``), so the dimension of that
space has to be small (the cost of each step is :math:`O(M^2 d^2 + M d^3)` for
:math:`M` operators and dimension :math:`d`).
"""

import warnings
from dataclasses import dataclass
from typing import Optional, Sequence, Set, Tuple

import numpy as np
from numpy.typing import NDArray
from qutip import Qobj

from qalma.model import SystemDescriptor
from qalma.operators.basic import Operator
from qalma.operators.product import ScalarOperator
from qalma.operators.states.gibbs import GibbsDensityOperator

__all__ = ["TomographyResult", "maxent_tomography"]

#: Absolute tolerance on the Hermiticity of the operators and on the imaginary
#: part of the expectation values.
_HERMITICITY_TOLERANCE = 1e-9
#: Constant of the sufficient decrease (Armijo) condition of the line search.
_ARMIJO = 1e-4
#: Slack of the sufficient decrease condition, for the round-off of
#: :math:`\Phi` close to the minimum.
_ROUNDOFF_SLACK = 1e-14


@dataclass(frozen=True)
class TomographyResult:
    r"""Result of :func:`maxent_tomography`.

    Attributes
    ----------
    state : GibbsDensityOperator
        The Max-Ent state :math:`\rho \propto e^{-K}`. If the sites of the
        reconstruction are not all the sites of the system, the state is the
        identity (the maximally mixed state) over the remaining ones.
    generator : Operator
        :math:`K = \sum_a \lambda_a O_a`, without normalization.
    multipliers : numpy.ndarray
        The coefficients :math:`\lambda_a`. If the operators are linearly
        dependent they are not unique: the Newton steps are of minimum norm.
    values : numpy.ndarray
        The expectation values that were asked for.
    reproduced : numpy.ndarray
        The expectation values of the operators in ``state``.
    residual : float
        ``max |reproduced - values|``.
    steps : int
        Number of Newton steps.
    converged : bool
        Whether ``residual`` reached the tolerance.
    log_partition : float
        :math:`\ln \mathrm{Tr}\, e^{-K}` over the ``sites`` of the
        reconstruction.
    rank : int
        Rank of the covariance matrix at the solution: the number of
        independent operators. If it is lower than the number of operators,
        they are linearly dependent in the state (or they are proportional to
        the identity).
    sites : tuple of str
        The sites over which the problem was solved, in the order of the
        tensor factors.
    """

    state: GibbsDensityOperator
    generator: Operator
    multipliers: NDArray
    values: NDArray
    reproduced: NDArray
    residual: float
    steps: int
    converged: bool
    log_partition: float
    rank: int
    sites: Tuple[str, ...]


def _spectral(
    matrices: NDArray, multipliers: NDArray
) -> Tuple[float, NDArray, NDArray]:
    """Return ``(ln Z, populations, eigenvectors)`` of ``exp(-sum lambda_a O_a)``."""
    generator = np.tensordot(multipliers, matrices, axes=(0, 0))
    energies, vectors = np.linalg.eigh(generator)
    shift = energies[0]
    weights = np.exp(-(energies - shift))
    norm = weights.sum()
    return float(-shift + np.log(norm)), weights / norm, vectors


def _rotate(matrices: NDArray, vectors: NDArray) -> NDArray:
    """Write the operators in the eigenbasis of the state."""
    return vectors.conj().T @ matrices @ vectors


def _means(rotated: NDArray, populations: NDArray) -> NDArray:
    """Expectation values of the (rotated) operators."""
    return np.real(np.einsum("aii,i->a", rotated, populations))


def _covariance(rotated: NDArray, populations: NDArray, means: NDArray) -> NDArray:
    r"""Kubo-Mori covariance matrix of the (rotated) operators.

    :math:`G_{ab} = \sum_{ij} L_{ij}\, \overline{A^a_{ij}} A^b_{ij}
    - \langle A^a\rangle \langle A^b\rangle`, with the logarithmic mean
    :math:`L_{ij} = (p_i - p_j) / (\ln p_i - \ln p_j)`. It is evaluated from the
    larger population, :math:`L_{ij} = p_{max} (1 - e^{-x})/x` with
    :math:`x = |\ln p_i - \ln p_j|`, which is stable for the tiny populations
    and for the almost degenerate ones.
    """
    n_ops, dim = rotated.shape[0], rotated.shape[1]
    log_p = np.log(np.maximum(populations, 1e-300))
    gap = np.abs(np.subtract.outer(log_p, log_p))
    small = gap < 1e-8
    ratio = np.where(
        small, 1.0 - gap / 2.0, -np.expm1(-gap) / np.where(small, 1.0, gap)
    )
    kernel = np.maximum.outer(populations, populations) * ratio
    flat = rotated.reshape(n_ops, dim * dim)
    cov = np.real((flat.conj() * kernel.reshape(-1)) @ flat.T)
    cov = cov - np.outer(means, means)
    return 0.5 * (cov + cov.T)


def _dense_operators(operators: Sequence[Operator], block: Tuple[str, ...]) -> NDArray:
    """Return the operators as dense Hermitian matrices over ``block``."""
    matrices = [op.to_qutip(block) for op in operators]
    dims = {q.shape[0] for q in matrices if isinstance(q, Qobj)}
    if not dims:
        raise ValueError("None of the operators acts over any site.")
    (dim,) = dims
    result = np.empty((len(operators), dim, dim), dtype=complex)
    for index, matrix in enumerate(matrices):
        if isinstance(matrix, Qobj):
            result[index] = matrix.full()
        else:
            result[index] = complex(matrix) * np.eye(dim)
    return result


def _check_inputs(matrices: NDArray, values: NDArray, tolerance: float) -> NDArray:
    """Check that the operators are Hermitian and consistent with the identity."""
    dim = matrices.shape[1]
    for index, matrix in enumerate(matrices):
        scale = max(1.0, float(np.abs(matrix).max()))
        if np.abs(matrix - matrix.conj().T).max() > _HERMITICITY_TOLERANCE * scale:
            raise ValueError(f"The operator {index} is not Hermitian.")
        matrices[index] = 0.5 * (matrix + matrix.conj().T)
        multiple = np.trace(matrices[index]).real / dim
        if np.abs(matrices[index] - multiple * np.eye(dim)).max() <= 1e-12 * scale:
            if abs(multiple - values[index]) > max(tolerance, 1e-9):
                raise ValueError(
                    f"The operator {index} is proportional to the identity "
                    f"({multiple:g}), so its expectation value cannot be "
                    f"{values[index]:g}."
                )
    return matrices


def _linear_combination(
    multipliers: NDArray, operators: Sequence[Operator], system: SystemDescriptor
) -> Operator:
    """Return ``sum_a multipliers[a] * operators[a]`` as an operator."""
    terms = [float(lam) * op for lam, op in zip(multipliers, operators) if lam != 0]
    if not terms:
        return ScalarOperator(0.0, system)
    result = terms[0]
    for term in terms[1:]:
        result = result + term
    return result


def maxent_tomography(
    operators: Sequence[Operator],
    values: Sequence[float],
    system: Optional[SystemDescriptor] = None,
    *,
    sites: Optional[Sequence[str]] = None,
    tolerance: float = 1e-10,
    max_steps: int = 100,
    initial: Optional[Sequence[float]] = None,
) -> TomographyResult:
    r"""Reconstruct the Max-Ent state with given expectation values.

    Finds :math:`\rho \propto \exp(-\sum_a \lambda_a O_a)` with
    :math:`\mathrm{Tr}(\rho O_a) = m_a`, as the minimum of the convex function
    :math:`\ln Z(\lambda) + \lambda\cdot m` (see the module documentation).
    Among all the states with those expectation values it is the one with the
    largest entropy.

    Parameters
    ----------
    operators : sequence of Operator
        Hermitian operators, over any sites of the system.
    values : sequence of float
        The expectation values of ``operators``.
    system : SystemDescriptor, optional
        The system. By default, the one of the first operator.
    sites : sequence of str, optional
        Sites over which the problem is solved, in the order of the tensor
        factors. By default, the sites where any operator acts. It has to
        contain them.
    tolerance : float, optional
        Tolerance on ``max |<O_a> - m_a|``. The default is ``1e-10``.
    max_steps : int, optional
        Maximum number of Newton steps. The default is 100.
    initial : sequence of float, optional
        Initial multipliers (for example, the ones of a nearby problem). The
        default is zero, the maximally mixed state.

    Returns
    -------
    TomographyResult
        The state and the diagnostics of the solution. If the iteration does
        not converge, a warning is issued and the last iterate is returned.

    Raises
    ------
    ValueError
        If an operator is not Hermitian, if the numbers of operators and
        values differ, if a value is complex, if an operator is proportional to
        the identity and its value is not the right one, if ``sites`` does not
        contain the sites of the operators, or if no operator acts on any
        site.

    Notes
    -----
    The values have to be in the interior of the set of the expectation values
    of the states. On its boundary (for example, ``<Sz> = 1/2`` for a spin 1/2:
    a pure state) the multipliers diverge, the iteration converges slowly or
    not at all, and ``converged`` is ``False``. Redundant operators are
    allowed: they only need to be consistent.

    The state is returned as :class:`~qalma.operators.states.gibbs.GibbsDensityOperator`
    of the generator :math:`K = \sum_a \lambda_a O_a`, over ``system``.
    """
    operators = tuple(operators)
    if not operators:
        raise ValueError("At least one operator is needed.")
    target = np.asarray(values)
    if target.shape != (len(operators),):
        raise ValueError(
            f"There are {len(operators)} operators and {target.size} values."
        )
    if np.iscomplexobj(target):
        if np.abs(target.imag).max() > _HERMITICITY_TOLERANCE * max(
            1.0, np.abs(target).max()
        ):
            raise ValueError("The expectation values of Hermitian operators are real.")
        target = target.real
    target = np.asarray(target, dtype=float)

    if system is None:
        system = operators[0].system
    acting: Set[str] = set()
    for operator in operators:
        acting.update(operator.acts_over())
    if sites is None:
        block = tuple(sorted(acting))
    else:
        block = tuple(sites)
        missing = acting.difference(block)
        if missing:
            raise ValueError(f"The sites {sorted(missing)} are not in `sites`.")
    matrices = _check_inputs(_dense_operators(operators, block), target, tolerance)
    n_ops = len(operators)

    multipliers = (
        np.zeros(n_ops)
        if initial is None
        else np.array(initial, dtype=float, copy=True)
    )
    if multipliers.shape != (n_ops,):
        raise ValueError("`initial` needs one multiplier per operator.")

    log_z, populations, vectors = _spectral(matrices, multipliers)
    phi = log_z + multipliers @ target
    rotated = _rotate(matrices, vectors)
    means = _means(rotated, populations)

    converged = False
    damping = 0.0
    steps = 0
    residual = float(np.abs(means - target).max())
    for steps in range(max_steps + 1):
        gradient = means - target
        residual = float(np.abs(gradient).max())
        if residual <= tolerance:
            converged = True
            break
        if steps == max_steps:
            break
        cov = _covariance(rotated, populations, means)
        accepted = False
        for _ in range(8):
            matrix = cov + damping * np.eye(n_ops) if damping else cov
            delta = np.linalg.lstsq(matrix, gradient, rcond=1e-12)[0]
            # Derivative of Phi along the step: -gradient . delta < 0.
            slope = -float(gradient @ delta)
            if slope < 0:
                length = 1.0
                for _ in range(40):
                    trial = multipliers + length * delta
                    trial_log_z, trial_pop, trial_vec = _spectral(matrices, trial)
                    trial_phi = trial_log_z + trial @ target
                    bound = (
                        phi
                        + _ARMIJO * length * slope
                        + _ROUNDOFF_SLACK * max(1.0, abs(phi))
                    )
                    if trial_phi <= bound:
                        accepted = True
                        break
                    length *= 0.5
            if accepted:
                break
            damping = max(10.0 * damping, 1e-8 * np.trace(cov) / n_ops + 1e-14)
        if not accepted:
            break
        multipliers, phi = trial, trial_phi
        populations, vectors = trial_pop, trial_vec
        rotated = _rotate(matrices, vectors)
        means = _means(rotated, populations)
        damping *= 0.1

    if not converged:
        warnings.warn(
            f"The Max-Ent reconstruction did not converge in {steps} steps: the "
            f"residual is {residual:.2e}. The expectation values may be on the "
            "boundary of the allowed ones (a pure state) or outside them.",
            UserWarning,
            stacklevel=2,
        )

    cov = _covariance(rotated, populations, means)
    rank = int(np.linalg.matrix_rank(cov, tol=1e-9 * max(1.0, np.abs(cov).max())))
    log_z = float(phi - multipliers @ target)
    generator = _linear_combination(multipliers, operators, system)
    return TomographyResult(
        state=GibbsDensityOperator(generator, system=system),
        generator=generator,
        multipliers=multipliers,
        values=target,
        reproduced=means,
        residual=residual,
        steps=steps,
        converged=converged,
        log_partition=log_z,
        rank=rank,
        sites=block,
    )
