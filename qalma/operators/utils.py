"""Utility functions used in Operator classes."""

import logging
from typing import TYPE_CHECKING, Any, Callable, Optional, Tuple

if TYPE_CHECKING:
    from qalma.model import SystemDescriptor

import numpy as np

from qalma.settings import (
    QALMA_INFER_ARITHMETICS,
)

logger = logging.getLogger(__name__)

__all__ = [
    "check_block_sites",
    "dense_kron",
    "find_arithmetic_implementation",
    "register_dispatch_fallback",
]


def dense_kron(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Kronecker product of two dense matrices.

    The same result as ``numpy.kron``, which for the small matrices of the
    local factors of an operator spends most of its time in the Python code
    that prepares the axes (7 us against 1.2 us for two 2x2 matrices, 10 us
    against 4 us for 16x2); the product is the broadcast of the two matrices
    and a reshape. Arguments that are not matrices are passed to
    ``numpy.kron``.

    Parameters
    ----------
    first, second : numpy.ndarray
        The matrices.

    Returns
    -------
    numpy.ndarray
        A new matrix of shape ``first.shape * second.shape`` (element-wise).
    """
    first, second = np.asarray(first), np.asarray(second)
    if first.ndim != 2 or second.ndim != 2:
        return np.kron(first, second)
    rows = first.shape[0] * second.shape[0]
    cols = first.shape[1] * second.shape[1]
    return (first[:, None, :, None] * second[None, :, None, :]).reshape(rows, cols)


def check_block_sites(
    system: "SystemDescriptor", block: Optional[Tuple[str, ...]]
) -> None:
    """Check that the sites of ``block`` belong to ``system``.

    This is the common validation of the argument ``block`` of ``to_qutip``:
    a name that is not a site of the system is an error, not something to
    ignore. Without a system (or without a block) there is nothing to check.

    Raises
    ------
    KeyError
        If ``block`` has a name that is not a site of ``system``.
    """
    if block is None or system is None:
        return
    sites = system.sites
    unknown = [site for site in block if site not in sites]
    if unknown:
        raise KeyError(
            f"to_qutip: {unknown} are not sites of the system "
            f"(block={tuple(block)})."
        )


# Classes that, when no handler is registered for them, use the handlers of
# another class (e.g. PauliStringOperator -> ProductOperator). This is
# independent of QALMA_INFER_ARITHMETICS: only explicitly declared
# substitutions are used.
DISPATCH_FALLBACK: dict = {}


def register_dispatch_fallback(cls: type, base: type) -> None:
    """Use the arithmetic handlers of ``base`` for ``cls`` when ``cls`` has none.

    ``cls`` must be a subclass of ``base`` whose instances provide the
    interface that the handlers of ``base`` rely on.
    """
    assert issubclass(cls, base)
    DISPATCH_FALLBACK[cls] = base


def find_arithmetic_implementation(
    op1: Any, op2: Any, dispatch_table: dict
) -> Optional[Callable]:
    """Lookup for the implementation of an arithmetic operation.

    Find the function that implements the operation op1 [operation] op2 in
    the dispatch table dispatch.

    If the combination of types is not already in the dispatch table,
    store it.
    """
    type_op1, type_op2 = type(op1), type(op2)
    # Explicitly declared substitutions first
    fallback_1 = DISPATCH_FALLBACK.get(type_op1, type_op1)
    fallback_2 = DISPATCH_FALLBACK.get(type_op2, type_op2)
    if (fallback_1, fallback_2) != (type_op1, type_op2):
        for key in (
            (fallback_1, type_op2),
            (type_op1, fallback_2),
            (fallback_1, fallback_2),
        ):
            func = dispatch_table.get(key, None)
            if func is not None:
                dispatch_table[(type_op1, type_op2)] = func
                return func

    op1_parent_classes = type_op1.__mro__
    op2_parent_classes = type_op2.__mro__
    # Go over the combinations of parent classes
    for lhf in op1_parent_classes:
        for rhf in op2_parent_classes:
            key = (lhf, rhf)
            if key in dispatch_table:
                func = dispatch_table[key]
                if QALMA_INFER_ARITHMETICS:
                    dispatch_table[(type_op1, type_op2)] = func
                    return func
                logger.warning("try with %s", func.__code__)
                return None

    # Last resource: try if the operands are instances of one of the keys
    # in the dispatch table.
    # Required for example for keys of the form (Operator, complex).

    for key, func in dispatch_table.items():
        if isinstance(op1, key[0]) and isinstance(op2, key[1]):
            func = dispatch_table[key]
            if QALMA_INFER_ARITHMETICS:
                dispatch_table[(type_op1, type_op2)] = func
                return func
            logger.warning("try with %s", func.__code__)
            return None
    return None
