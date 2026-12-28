"""Default entry point of the variational mean-field approximation."""

from typing import Optional

from qalma.model import SystemDescriptor
from qalma.operators import Operator
from qalma.operators.states import ProductDensityOperator

from .symmetry_breaking import symmetry_breaking_mfa

__all__ = ["variational_mfa"]


def variational_mfa(
    k: Operator,
    system: Optional[SystemDescriptor] = None,
    numfields: int = 6,
    n_attempts: int = 4,
    sigma_ref: Optional[ProductDensityOperator] = None,
    seed: Optional[int] = 0,
    **kwargs,
) -> ProductDensityOperator:
    r"""Variational mean-field approximation of :math:`e^{-k}/Z`.

    This is the recommended entry point. The generator ``k`` is projected to
    a quadratic (2-body) form, a mean-field state with ``numfields``
    auxiliary fields is optimised, and the result is improved by a
    self-consistent loop (see
    :func:`~qalma.meanfield.variational.variational_quadratic_mfa`).
    The loop starts from a state with a small random local perturbation, so
    that the symmetries of ``k`` are broken from the beginning. Without it,
    the symmetric fixed point can trap the iteration (for instance, in
    chiral models without external field). See
    :func:`~qalma.meanfield.symmetry_breaking.symmetry_breaking_mfa`.

    Parameters
    ----------
    k : Operator
        The generator of the Gibbs state, i.e. ``beta * H``, as an
        :class:`Operator` or a QuTiP operator.
    system : SystemDescriptor, optional
        The system. It is used only if ``k`` is a QuTiP operator, whose tensor
        factors are the sites of ``system`` in their order. If ``k`` is an
        :class:`Operator`, ``system`` is ignored and the system is
        ``k.system``.
    numfields : int, optional
        Number of auxiliary fields. The default is 6.
    n_attempts : int, optional
        Number of random perturbations tried. The state with the lowest
        variational free energy is returned. The cost grows linearly with it.
        The default is 4, since a single attempt can miss the minimum (for
        instance, with long-range interactions).
    sigma_ref : ProductDensityOperator, optional
        Warm start (for instance, the solution at a neighbouring point of a
        parameter sweep). It competes with the perturbed attempts.
    seed : int, optional
        Seed of the random perturbations. The default is 0, so the result
        is reproducible. Use ``None`` for a different result on each call.
    **kwargs
        Forwarded to :func:`~qalma.meanfield.symmetry_breaking.symmetry_breaking_mfa`
        (``epsilon``, ``max_self_consistent_steps``, ``method``, ...).

    Returns
    -------
    ProductDensityOperator
        The best variational product state found.
    """
    return symmetry_breaking_mfa(
        k,
        system,
        numfields=numfields,
        n_attempts=n_attempts,
        sigma_ref=sigma_ref,
        seed=seed,
        **kwargs,
    )
