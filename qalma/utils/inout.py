"""Utility functions for export objects into different formats."""

import numbers
from typing import TYPE_CHECKING, Union, cast

import numpy as np
import qutip  # type: ignore[import-untyped]

if TYPE_CHECKING:
    from qalma.operators import Operator

__all__ = [
    "matrix_to_wolfram",
    "operator_to_wolfram",
]


def operator_to_wolfram(operator: Union["Operator", qutip.Qobj]) -> str:
    """Wolfram Language (WL) representation of an operator.

    Produce a string with a Wolfram Mathematica expression representing the
    operator. The expression depends on the type of ``operator``:

    * If it has a ``to_wolfram`` method, that method is used.
    * A ``qutip.Qobj`` is exported as a matrix, as
      :func:`~qalma.utils.matrix_to_wolfram` does.
    * A sum operator is exported as the sum of its terms. Null terms are skipped.
    * A local operator or a product operator is exported as a
      ``KroneckerProduct`` with one factor for each site of the system, in the
      order of the sites of the system. The sites on which the operator does not
      act contribute with the identity. A prefactor different from 1 multiplies
      the product.
    * Any other operator is converted to a ``Qobj`` and exported as a matrix.

    Parameters
    ----------
    operator: Operator or qutip.Qobj
        The operator to be exported.

    Returns
    -------
    str
        A WL expression that can be pasted into a Mathematica notebook.

    Examples
    --------
    >>> import qutip
    >>> print(operator_to_wolfram(qutip.sigmax()))
    {
    {0.0, 1.0},
    {1.0, 0.0}
    }

    For a system of two spins 1/2 (:func:`~qalma.model.build_spin_chain`), the
    operator :math:`S^x_0` is exported as a Kronecker product with the identity
    on the second site:

    >>> from qalma.model import build_spin_chain
    >>> system = build_spin_chain(2)
    >>> print(operator_to_wolfram(system.site_operator("Sx", "1[0]")))
    KroneckerProduct[{
    {0.0, 0.5},
    {0.5, 0.0}
    }, {
    {1.0, 0.0},
    {0.0, 1.0}
    }]

    """
    # pylint: disable=import-outside-toplevel
    from qutip import Qobj

    from qalma.operators.arithmetic import SumOperator
    from qalma.operators.basic import LocalOperator, Operator
    from qalma.operators.product import ProductOperator

    def get_site_identity(site_name):
        """The identity operator of the site."""
        site_spec = sites[site_name]
        if "operators" in site_spec:
            return site_spec["operators"]["identity"]
        dim = dimensions[site_name]
        result = qutip.qeye(dim)
        site_spec["operators"] = {"identity": result}
        return result

    if hasattr(operator, "to_wolfram"):
        return operator.to_wolfram()

    if isinstance(operator, Qobj):
        data = operator.data
        if hasattr(data, "toarray"):
            array = data.toarray()
        elif hasattr(data, "to_array"):
            array = data.to_array()
        else:
            raise TypeError((f"Do not know how to convert {type(data)} into a ndarray"))

        assert len(array.shape) == 2, f"the shape  {array.shape} is not a matrix"
        return matrix_to_wolfram(array)

    if isinstance(operator, SumOperator):
        assert all(isinstance(term, Operator) for term in operator.terms)
        terms = [operator_to_wolfram(term) for term in operator.terms]
        terms = [term for term in terms if term != "0"]
        return "(" + " + ".join(terms) + ")"

    sites = operator.system.sites
    dimensions = operator.system.dimensions
    prefactor = operator.prefactor
    if prefactor == 0:
        return "0"

    prefix = "KroneckerProduct["
    if prefactor != 1:
        prefix = f"({prefactor}) * " + prefix

    if isinstance(operator, LocalOperator):
        local_site = operator.site
        factors = [
            operator.operator_qutip if site == local_site else get_site_identity(site)
            for site in dimensions
        ]
        factors_str = [operator_to_wolfram(factor) for factor in factors]

        return prefix + ", ".join(factors_str) + "]"

    if isinstance(operator, ProductOperator):
        factors = [
            operator.site_factors_qutip.get(site, get_site_identity(site))
            for site in dimensions
        ]
        factors_str = [operator_to_wolfram(factor) for factor in factors]

        return prefix + ", ".join(factors_str) + "]"

    if hasattr(operator, "prefactor"):
        return (
            "("
            + str(prefactor)
            + ") * "
            + operator_to_wolfram((operator / prefactor).to_qutip())
        )

    return operator_to_wolfram(operator.to_qutip())


def _number_to_wolfram(num) -> str:
    """WL representation of an integer, real or complex number.

    Integers are exported as WL integers (``3``), reals as machine reals
    (``3.0``, ``1.5*^-10``) and complex numbers using ``I`` for the imaginary
    unit.
    """
    if not isinstance(num, numbers.Number) or isinstance(num, (bool, np.bool_)):
        raise TypeError(f"{type(num)} {num} is not an integer, float or complex.")

    if isinstance(num, numbers.Integral):
        return str(int(num))
    if isinstance(num, numbers.Real):
        return str(num).replace("e", "*^")
    # At this point ``num`` is a complex number.
    cnum = cast(numbers.Complex, num)
    if cnum.imag == 0:
        return str(cnum.real).replace("e", "*^")
    return (
        str(cnum).replace("(", "").replace(")", "").replace("e", "*^").replace("j", "I")
    )


def matrix_to_wolfram(matr: Union[np.ndarray, numbers.Number]) -> str:
    """Produce a string representing the data in the matrix.

    Parameters
    ----------
    matr: numpy.ndarray or number
        A two-dimensional array of integer, real or complex numbers, or a
        single number.

    Returns
    -------
    str
        A WL expression: a list of lists for an array, or the number.
        Integer entries are exported as WL integers, and the remaining real
        entries as machine reals. Complex numbers are written with ``I`` as the
        imaginary unit, and ``e`` in the exponent is replaced by ``*^``.

    Raises
    ------
    TypeError
        If ``matr`` is not a number or an array, or if the array contains
        values that are not integer, real or complex numbers (booleans and
        strings, for instance).
    ValueError
        If ``matr`` is an array that is not two-dimensional.

    Examples
    --------
    >>> import numpy as np
    >>> print(matrix_to_wolfram(np.array([[1, 0], [0, -2]])))
    {
    {1, 0},
    {0, -2}
    }
    >>> print(matrix_to_wolfram(np.array([[1.5, 2j]])))
    {
    {1.5, 2I}
    }

    """
    if not isinstance(matr, (np.ndarray, numbers.Number)):
        raise TypeError(f"{type(matr)} is not ndarray or number")

    if isinstance(matr, np.ndarray):
        if matr.ndim != 2:
            raise ValueError(f"the shape {matr.shape} is not a matrix")
        rows = [
            "{" + (", ".join(_number_to_wolfram(elem) for elem in row)) + "}"
            for row in matr
        ]
        return "{\n" + ",\n".join(rows) + "\n}"
    return _number_to_wolfram(matr)
