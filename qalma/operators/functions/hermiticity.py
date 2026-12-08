"""Functions for operators."""

from numbers import Complex, Real

# from collections.abc import Iterable
# from typing import Callable, List, Optional, Tuple
from typing import Any, Tuple

from qalma.operators.basic import (
    Operator,
)

__all__ = ["compute_dagger", "hermitian_and_antihermitian_parts"]


def compute_dagger(operator: Any) -> Any:
    """Compute the adjoint of ``operator``.

    Parameters
    ----------
    operator : Operator, qutip.Qobj or number
        Any object with a ``dag`` method, or a number.

    Returns
    -------
    Operator, qutip.Qobj or number
        The adjoint. For a number, its complex conjugate (a real number if
        the imaginary part is zero).
    """
    if isinstance(operator, Real):
        return operator
    if isinstance(operator, Complex):
        if operator.imag == 0:
            return operator.real
        return operator.conjugate()
    return operator.dag()


def hermitian_and_antihermitian_parts(operator: Operator) -> Tuple[Operator, Operator]:
    """Decompose an operator Q as A + i B with A and B self-adjoint operators."""
    return operator.hermitian_part(), (operator * (-1j)).hermitian_part()
