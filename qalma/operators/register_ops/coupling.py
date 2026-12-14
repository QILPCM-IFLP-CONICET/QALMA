"""Arithmetic bindings for CouplingOperator.

Sums keep it as a term. Multiplying by a real number scales the couplings;
any other product expands it.
"""

import numpy as np

from qalma.operators.arithmetic import OneBodyOperator, SumOperator
from qalma.operators.basic import LocalOperator, Operator
from qalma.operators.block import BlockOperator
from qalma.operators.coupling import CouplingOperator
from qalma.operators.product import ProductOperator, ScalarOperator
from qalma.operators.quadratic import QuadraticFormOperator

from ._common import NUMERIC_TYPES

_OPERATOR_TYPES = (
    Operator,
    BlockOperator,
    LocalOperator,
    OneBodyOperator,
    ProductOperator,
    QuadraticFormOperator,
)


def _times_number(coupling: CouplingOperator, value):
    if np.imag(value) == 0:
        return coupling.scaled(float(np.real(value)))
    return coupling.as_sum_of_products() * value


@Operator.register_add_handler(
    [(CouplingOperator, t) for t in _OPERATOR_TYPES + (ScalarOperator,)]
    + [(CouplingOperator, CouplingOperator)]
)
def _(coupling: CouplingOperator, other: Operator):
    if not other:
        return coupling
    system = coupling.system.union(other.system)
    isherm = other.isherm or None
    return SumOperator((coupling, other), system, isherm)


@Operator.register_add_handler([(SumOperator, CouplingOperator)])
def _(sum_op: SumOperator, coupling: CouplingOperator):
    system = sum_op.system.union(coupling.system)
    isherm = sum_op._isherm or None
    return SumOperator(sum_op.terms + (coupling,), system, isherm)


@Operator.register_add_handler([(CouplingOperator, t) for t in NUMERIC_TYPES])
def _(coupling: CouplingOperator, value):
    if not value:
        return coupling
    return coupling + ScalarOperator(value, coupling.system)


@Operator.register_mul_handler(
    [(t, CouplingOperator) for t in NUMERIC_TYPES]
    + [(CouplingOperator, t) for t in NUMERIC_TYPES]
)
def _(first, second):
    if isinstance(first, CouplingOperator):
        return _times_number(first, second)
    return _times_number(second, first)


@Operator.register_mul_handler(
    [(CouplingOperator, ScalarOperator), (ScalarOperator, CouplingOperator)]
)
def _(first, second):
    if isinstance(first, CouplingOperator):
        return _times_number(first, second.prefactor)
    return _times_number(second, first.prefactor)


@Operator.register_mul_handler([(CouplingOperator, CouplingOperator)])
def _(first, second):
    return first.as_sum_of_products() * second.as_sum_of_products()


@Operator.register_mul_handler(
    [(CouplingOperator, t) for t in _OPERATOR_TYPES + (SumOperator,)]
)
def _(coupling: CouplingOperator, other: Operator):
    return coupling.as_sum_of_products() * other


@Operator.register_mul_handler(
    [(t, CouplingOperator) for t in _OPERATOR_TYPES + (SumOperator,)]
)
def _(other: Operator, coupling: CouplingOperator):
    return other * coupling.as_sum_of_products()
