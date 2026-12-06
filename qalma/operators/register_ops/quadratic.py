"""Arithmetic bindings for QuadraticFormOperator.

Covers:
  - QuadraticFormOperator + Number
  - QuadraticFormOperator + OneBodyOperator / ScalarOperator / LocalOperator
  - QuadraticFormOperator + ProductOperator / BlockOperator
  - QuadraticFormOperator * Number  (and reversed)
  - QuadraticFormOperator * ScalarOperator  (and reversed)
  - QuadraticFormOperator * any Operator  (and reversed, via as_sum_of_products)
"""

from qalma.operators.arithmetic import OneBodyOperator, SumOperator
from qalma.operators.basic import LocalOperator, Operator
from qalma.operators.block import BlockOperator
from qalma.operators.product import ProductOperator, ScalarOperator
from qalma.operators.quadratic import QuadraticFormOperator

from ._common import NUMERIC_TYPES


def _scaled(qf_operator: QuadraticFormOperator, value, system=None):
    """Return ``value * qf_operator`` (``value`` is a number)."""
    linear_term = qf_operator.linear_term
    offset = qf_operator.offset
    if linear_term is not None:
        linear_term = (value * linear_term).simplify()
    if offset is not None:
        offset = value * offset
    return QuadraticFormOperator(
        qf_operator.basis,
        tuple(w * value for w in qf_operator.weights),
        system or qf_operator.system,
        linear_term,
        offset,
    )


@Operator.register_add_handler([(QuadraticFormOperator, QuadraticFormOperator)])
def _(qf_1: QuadraticFormOperator, qf_2: QuadraticFormOperator):
    if not qf_2:
        return qf_1
    if not qf_1:
        return qf_2
    system = qf_1.system or qf_2.system
    linear_terms = [t for t in (qf_1.linear_term, qf_2.linear_term) if t is not None]
    offsets = [t for t in (qf_1.offset, qf_2.offset) if t is not None]
    return QuadraticFormOperator(
        qf_1.basis + qf_2.basis,
        qf_1.weights + qf_2.weights,
        system,
        sum(linear_terms[1:], linear_terms[0]) if linear_terms else None,
        sum(offsets[1:], offsets[0]) if offsets else None,
    )


@Operator.register_add_handler(
    [(QuadraticFormOperator, t) for t in NUMERIC_TYPES]
    + [
        (QuadraticFormOperator, op_type)
        for op_type in (OneBodyOperator, ScalarOperator, LocalOperator)
    ]
)
def _(qf_operator: QuadraticFormOperator, op_other: Operator):
    if not op_other:
        return qf_operator
    linear_term = qf_operator.linear_term
    if isinstance(op_other, NUMERIC_TYPES):
        op_other = ScalarOperator(op_other, qf_operator.system)
    linear_term = (
        op_other if linear_term is None else (linear_term + op_other).simplify()
    )
    return QuadraticFormOperator(
        qf_operator.basis,
        qf_operator.weights,
        qf_operator.system,
        linear_term,
        qf_operator.offset,
    )


@Operator.register_add_handler(
    [(QuadraticFormOperator, op_type) for op_type in (ProductOperator, BlockOperator)]
)
def _(qf_operator: QuadraticFormOperator, op_other: Operator):
    if not op_other:
        return qf_operator
    offset = qf_operator.offset
    offset = op_other if offset is None else offset + op_other
    return QuadraticFormOperator(
        qf_operator.basis,
        qf_operator.weights,
        qf_operator.system,
        qf_operator.linear_term,
        offset,
    )


@Operator.register_mul_handler(
    [(t, QuadraticFormOperator) for t in NUMERIC_TYPES]
    + [(QuadraticFormOperator, t) for t in NUMERIC_TYPES]
)
def _(first, second):
    if isinstance(first, QuadraticFormOperator):
        return _scaled(first, second)
    return _scaled(second, first)


@Operator.register_mul_handler(
    [(QuadraticFormOperator, ScalarOperator), (ScalarOperator, QuadraticFormOperator)]
)
def _(first, second):
    qf_operator, sc_operator = (
        (first, second) if isinstance(first, QuadraticFormOperator) else (second, first)
    )
    system = qf_operator.system.union(sc_operator.system)
    return _scaled(qf_operator, sc_operator.prefactor, system)


@Operator.register_mul_handler([(QuadraticFormOperator, QuadraticFormOperator)])
def _(op_1: QuadraticFormOperator, op_2: QuadraticFormOperator):
    return op_1.as_sum_of_products() * op_2.as_sum_of_products()


@Operator.register_mul_handler(
    [
        (op_type, QuadraticFormOperator)
        for op_type in (
            Operator,
            LocalOperator,
            ProductOperator,
            SumOperator,
            OneBodyOperator,
            BlockOperator,
        )
    ]
)
def _(op1: Operator, op2: QuadraticFormOperator):
    return op1 * op2.as_sum_of_products()


@Operator.register_mul_handler(
    [
        (QuadraticFormOperator, op_type)
        for op_type in (
            Operator,
            LocalOperator,
            ProductOperator,
            SumOperator,
            OneBodyOperator,
            BlockOperator,
        )
    ]
)
def _(op_1: QuadraticFormOperator, op_2: Operator):
    return op_1.as_sum_of_products() * op_2
