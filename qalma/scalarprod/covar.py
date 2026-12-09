"""Functions implementing the Covariance Scalar Product.

The covariance scalar product is the one introduced in
:cite:t:`PerezMatera2024`.
"""

# from datetime import datetime
from typing import Callable, Dict, Generator, List, Optional, Tuple, cast

import numpy as np
from numpy import real
from numpy.typing import NDArray
from qutip import Qobj

from qalma.operators import Operator, iterable_to_operator
from qalma.operators.functions import anticommutator
from qalma.operators.states import ProductDensityOperator
from qalma.settings import QALMA_TOLERANCE

from ._cov_fast import DenseTermCache, fast_cov_prod_sp

#  ### Functions that build the scalar products ###

__all__ = [
    "ErrorCummulator",
    "CovariantScalarProductFunction",
    "trim_terms_by_tolerance",
]

#: Use the fast kernel of :mod:`qalma.scalarprod._cov_fast` for product
#: states. Set to ``False`` to always use the general implementation.
USE_FAST_KERNEL = True


class ErrorCummulator:
    """
    Error Cummulator.

    A class to track the accumulated error introduced by discarding terms
    into a sum.
    """

    tol: float
    rem_terms: int
    error: float

    def __init__(self, tol, num_terms):
        self.tol = tol
        self.rem_terms = num_terms
        self.error = 0.0
        self.margin = tol

    def query(self, mag, steps=1) -> bool:
        """
        Check if a the magnitud of a term affects the norm of the sum.

        Check if mag times the remaining number of terms is below the
        difference between the tolerance and the accumulated error.
        """
        margin = self.margin
        result = margin > mag and margin > mag * self.rem_terms
        if result:
            self.error += mag
            self.margin -= mag
        self.rem_terms -= steps
        return result


class CovariantScalarProductFunction:
    r"""
    Covariant Scalar Product function.

    A callable object that computes the Covariance scalar product of two
    operators, relative to a given reference state sigma.

    If any of the operands is a ``qutip.Qobj``, the other operand and the
    reference state are converted to ``Qobj`` over all the sites of the
    system (in the order of ``system.sites``), and the scalar product is
    evaluated with the dense matrices as
    :math:`\frac{1}{2}\mathrm{Tr}(\sigma\{op_1^\dagger, op_2\})`.
    """

    def __init__(self, state):
        if hasattr(state, "to_product_state"):
            state = state.to_product_state()
        self.sigma = state
        self._fast_cache = (
            DenseTermCache(state) if isinstance(state, ProductDensityOperator) else None
        )

    def __call__(self, op1, op2):
        """Evaluate the scalar product."""
        sigma = self.sigma

        if isinstance(op1, Qobj) or isinstance(op2, Qobj):
            return self._dense_sp(op1, op2)

        if hasattr(sigma, "terms"):
            return compute_cov_mix_sp(
                self.sigma, op1.simplify().flat(), op2.simplify().flat()
            )

        if isinstance(sigma, ProductDensityOperator):
            result = compute_cov_prod_sp(
                self.sigma,
                op1.simplify().flat(),
                op2.simplify().flat(),
                fast_cache=self._fast_cache,
            )
            return result

        # The remaining code computes the scalar product for generic states.
        if op1 is op2:
            op1 = op1.simplify()
            op1_herm = op1.isherm
            return (
                abs(sigma.expect(op1 * op1))
                if op1_herm
                else abs(0.5 * sigma.expect(anticommutator(op1.dag(), op1).simplify()))
            )

        op1 = op1.simplify()
        op1_herm = op1.isherm
        op2 = op2.simplify()
        op2_herm = op2.isherm

        if op1_herm:
            if op2_herm:
                o1o2 = (op1 * op2).simplify()
                return real(sigma.expect(o1o2))
            op1_dag = op1
        else:
            op1_dag = op1.dag()
        if op1_dag is op2:
            return sigma.expect((op1_dag * op2).simplify())
        return 0.5 * sigma.expect(anticommutator(op1_dag, op2).simplify())

    def _dense_sp(self, op1, op2):
        """Evaluate the scalar product with dense matrices.

        Used when any of the operands is a ``qutip.Qobj``. The reference state
        and the operand that is not a ``Qobj`` are converted to ``Qobj`` acting
        on all the sites of the system.
        """
        rho = self.sigma.to_qutip()
        same = op1 is op2
        q_1 = op1 if isinstance(op1, Qobj) else op1.to_qutip()
        q_2 = q_1 if same else (op2 if isinstance(op2, Qobj) else op2.to_qutip())
        for q_op in (q_1, q_2):
            if q_op.dims != rho.dims:
                raise ValueError(
                    f"The dimensions {q_op.dims} of the operator do not match "
                    f"those of the state {rho.dims}: a Qobj must act on all the "
                    "sites of the system, in the order of system.sites."
                )
        q_1_dag = q_1.dag()
        value = 0.5 * (rho * (q_1_dag * q_2 + q_2 * q_1_dag)).tr()
        return float(np.real(value)) if same else complex(value)

    def compute_cross_gram_matrix(
        self, basis_1: Tuple[Operator, ...], basis_2: Tuple[Operator, ...]
    ) -> NDArray:
        """Compute the cross gram matrix for basis basis_1 and basis_2.

        Operators are assumed to be hermitian.
        """
        sigma = self.sigma
        basis_1 = tuple(b.simplify().flat() for b in basis_1)
        basis_2 = tuple(b.simplify().flat() for b in basis_2)
        isherm = all(all(b.isherm for b in basis) for basis in (basis_1, basis_2))
        basis_1_size = len(basis_1)
        basis_2_size = len(basis_2)
        cross_gram_matrix = np.zeros(
            (
                basis_1_size,
                basis_2_size,
            ),
            dtype=float if isherm else complex,
        )
        if isinstance(sigma, ProductDensityOperator):
            av_cache: Dict[Operator, complex] = {}

            def _sp(op1, op2):
                return compute_cov_prod_sp(
                    self.sigma, op1, op2, av_cache, fast_cache=self._fast_cache
                )

            for i in range(basis_1_size):
                for j in range(basis_2_size):
                    cross_gram_matrix[i, j] = _sp(basis_1[i], basis_2[j])
            return cross_gram_matrix
        if hasattr(sigma, "terms"):
            return sum(
                (
                    CovariantScalarProductFunction(term).compute_cross_gram_matrix(
                        basis_1, basis_2
                    )
                    * term.prefactor
                    for term in sigma.terms
                ),
                cross_gram_matrix,
            )

        operators_dict = {}
        for i in range(basis_1_size):
            for j in range(basis_2_size):
                operators_dict[
                    (
                        i,
                        j,
                    )
                ] = (basis_1[i] * basis_2[j]).simplify()

        coeffs_dict = self.sigma.expect(operators_dict)
        cross_gram_matrix = np.zeros(
            (
                basis_1_size,
                basis_2_size,
            ),
            dtype=float,
        )
        for pos, val in coeffs_dict.items():
            i, j = pos
            cross_gram_matrix[i, j] = np.real(val)
        return cross_gram_matrix

    def compute_gram_matrix(self, basis: Tuple[Operator, ...]) -> NDArray:
        """
        Compute the Gram's matrix for hermitian basis.

        Compute the gram matrix associated to the hermitian operators
        specified in `basis`.
        """
        basis_size = len(basis)
        sigma = self.sigma

        basis = tuple(b.simplify().flat() for b in basis)
        isherm = all(b.isherm for b in basis)
        gram_matrix = np.zeros(
            (
                basis_size,
                basis_size,
            ),
            dtype=float if isherm else complex,
        )
        if isinstance(sigma, ProductDensityOperator):
            av_cache: Dict[Operator, complex] = {}

            def _sp(op1, op2):
                return compute_cov_prod_sp(
                    self.sigma, op1, op2, av_cache, fast_cache=self._fast_cache
                )

            for i in range(basis_size):
                for j in range(basis_size):
                    if i > j:
                        continue
                    value = _sp(basis[i], basis[j])
                    gram_matrix[i, j] = value
                    if i < j:
                        gram_matrix[j, i] = value
            return gram_matrix

        if hasattr(sigma, "terms"):
            return sum(
                (
                    CovariantScalarProductFunction(term).compute_gram_matrix(basis)
                    * term.prefactor
                    for term in sigma.terms
                ),
                gram_matrix,
            )

        operators_dict = {}
        for i in range(basis_size):
            for j in range(i + 1):
                operators_dict[
                    (
                        i,
                        j,
                    )
                ] = (basis[i] * basis[j]).simplify()

        coeffs_dict = self.sigma.expect(operators_dict)
        gram_matrix = np.zeros(
            (
                basis_size,
                basis_size,
            )
        )

        for pos, val in coeffs_dict.items():
            i, j = pos
            if i == j:
                gram_matrix[i, i] = np.abs(val)
            else:
                val = np.real(val)
                gram_matrix[i, j] = gram_matrix[j, i] = val
        return gram_matrix


def compute_cov_mix_sp(rho, op1: Operator, op2: Operator) -> complex:
    """Compute the covariance scalar product relative to a mixture state."""
    return sum(
        CovariantScalarProductFunction(term)(op1, op2) * term.prefactor
        for term in rho.terms
    )


def compute_cov_prod_sp(
    rho: ProductDensityOperator,
    op1: Operator,
    op2: Operator,
    av_cache: Optional[Dict[Operator, complex]] = None,
    fast_cache: Optional[DenseTermCache] = None,
) -> complex:
    """Compute the covariance scalar product associated to a product state.

    When :data:`USE_FAST_KERNEL` is set and all the terms of both operators
    are supported, the product is computed by
    :func:`~qalma.scalarprod._cov_fast.fast_cov_prod_sp`, visiting only pairs
    of terms with overlapping supports; ``fast_cache`` keeps its data between
    calls with the same ``rho``. Otherwise, the general implementation is used.
    """
    if USE_FAST_KERNEL:
        hermitian = op1.isherm if op1 is op2 else (op1.isherm and op2.isherm)
        value = fast_cov_prod_sp(rho, op1, op2, hermitian, fast_cache)
        if value is not None:
            return float(np.real(value)) if op1 is op2 else value
    if av_cache is None:
        av_cache = {}
    if op1 is op2:
        if op1.isherm:
            return _compute_cov_prod_normsq(
                rho, op1, term_sp=_term_sp_cov_prod_h, av_cache=av_cache
            )
        return _compute_cov_prod_normsq(rho, op1, av_cache=av_cache)

    if op1.isherm:
        if op2.isherm:
            return _compute_cov_prod_sp_h(rho, op1, op2, av_cache=av_cache)
    return _compute_cov_prod_sp_g(rho, op1, op2, av_cache=av_cache)


def compute_list_terms_with_norms(
    rho: ProductDensityOperator, terms=Tuple[Operator, ...]
) -> List[Tuple[float, Operator]]:
    """
    Compute the list of terms and norms.

    Return a list of terms that decompose operator with their corresponding
    squared covar norms relative to rho, sorted in norm decreasing order.
    """
    return sorted(
        [
            (
                np.abs(cast(complex, rho.expect(term.dag() * term))) ** 0.5,
                term,
            )
            for term in terms
        ],
        key=lambda x: -x[0],
    )


def remove_under_tolerance_terms(
    terms_with_norms=Tuple[Operator, ...], tol=QALMA_TOLERANCE
) -> List[Tuple[float, Operator]]:
    """
    Return a list of terms of the decomposition of an operator, ordered by norm.

    Return a list of terms that decompose operator with their corresponding
    squared covar norms relative to rho, sorted in norm decreasing order.
    """
    n = len(terms_with_norms)
    error = 0.0
    # Drop the smallest terms only while the accumulated norm stays below tol.
    while n > 1 and error + terms_with_norms[n - 1][0] < tol:
        n = n - 1
        error += terms_with_norms[n][0]

    return terms_with_norms[:n]


def trim_terms_by_tolerance(
    sigma: ProductDensityOperator, operator: Operator, tol: float = QALMA_TOLERANCE
) -> Operator:
    """
    Compute the square of covariance norm, and trim contributions under a threshold.

    Compute squared norms of each term, and remove those with smaller
    norm.
    """
    isherm = operator.isherm
    system = operator.system
    terms = operator.flat().terms if hasattr(operator, "terms") else (operator,)
    terms_with_norms: List[Tuple[float, Operator]] = compute_list_terms_with_norms(
        sigma, terms
    )
    terms_with_norms = remove_under_tolerance_terms(terms_with_norms, tol)
    return iterable_to_operator(
        (term[1] for term in terms_with_norms), system, isherm=isherm
    )


def _expect_value_cache(
    rho: ProductDensityOperator,
    op: Operator,
    cache: Optional[Dict[Operator, complex]] = None,
) -> complex:
    if cache is None:
        return cast(complex, rho.expect(op))
    try:
        return cache[op]
    except KeyError:
        cache[op] = val = cast(complex, rho.expect(op))
        return val


def _term_sp_cov_prod_g(
    rho: ProductDensityOperator,
    op1: Operator,
    op2: Operator,
    av_cache: Optional[Dict[Operator, complex]] = None,
) -> complex:
    """
    Compute the covariance scalar product for single term hermitian operators.

    Compute the cov scalar product associated to rho for two hermitian
    single-term operators.
    """
    overlap = op1.acts_over().intersection(op2.acts_over())
    if overlap:
        op1_red = op1.reduce(overlap, rho).dag()
        op2_red = op2.reduce(overlap, rho)
        return 0.5 * (cast(complex, rho.expect(op1_red * op2_red + op2_red * op1_red)))

    av_1 = _expect_value_cache(rho, op1, av_cache)
    av_2 = _expect_value_cache(rho, op2, av_cache)
    return np.conj(av_1) * av_2


def _term_sp_cov_prod_h(
    rho: ProductDensityOperator,
    op1: Operator,
    op2: Operator,
    av_cache: Optional[Dict[Operator, complex]] = None,
) -> float:
    """
    Compute the square of covariance norm for single term operators.

    Compute the cov scalar product associated to rho for two hermitian
    single-term operators.
    """
    overlap = op1.acts_over().intersection(op2.acts_over())
    if overlap:
        op1_red = op1.reduce(overlap, rho)
        op2_red = op2.reduce(overlap, rho)
        return np.real(cast(complex, rho.expect(op1_red * op2_red)))

    av_1 = _expect_value_cache(rho, op1, av_cache)
    av_2 = _expect_value_cache(rho, op2, av_cache)
    return np.real(av_1 * av_2)


def _compute_cov_prod_normsq(
    rho: ProductDensityOperator,
    op1: Operator,
    tol: float = QALMA_TOLERANCE,
    term_sp: Callable = _term_sp_cov_prod_g,
    av_cache: Optional[Dict[Operator, complex]] = None,
) -> float:
    """
    Compute the square of covariance norm for general operators.

    Compute the square of the induced norm by the covariance scalar product
    associated to a product state for general operators.
    """
    terms_1 = op1.terms if hasattr(op1, "terms") else [op1]
    len_terms = len(terms_1)
    discard_check = ErrorCummulator(tol, len_terms * (len_terms - 1))
    terms_with_norms = compute_list_terms_with_norms(rho, terms_1)
    result: float = sum(n**2 for n, t in terms_with_norms)
    if av_cache is None:
        av_cache = {}

    def iterator():
        """Yield the index pairs ``(i, j)`` with ``i < j``, from the last term backwards."""
        for j in range(len_terms - 1, -1, -1):
            for i in range(j - 1, -1, -1):
                yield (
                    (
                        i,
                        j,
                    )
                )

    for i, j in iterator():
        norm1, t1 = terms_with_norms[i]
        norm2, t2 = terms_with_norms[j]
        if discard_check.query(2 * norm1 * norm2, 2):
            continue
        result += 2 * np.real(term_sp(rho, t1, t2, av_cache))
    return result


def _cov_prod_sp_index_iterator(m_1: int, m_2: int) -> Generator:
    """Yield (i, j) index pairs for the covariance scalar-product accumulation loop.

    Pairs are ordered so that the smallest-norm contributions come first,
    allowing :class:`ErrorCummulator` to prune the iteration early.

    Parameters
    ----------
    m_1, m_2:
        Last valid indices for the first and second term lists (both sorted
        in ascending norm order).
    """
    for j in range(m_2, m_1, -1):
        for i in range(m_1, -1, -1):
            yield (i, j)
    for j in range(m_1, -1, -1):
        yield (j, j)
        for i in range(j - 1, -1, -1):
            yield (i, j)
            yield (j, i)


def _compute_cov_prod_sp(
    rho: ProductDensityOperator,
    op1: Operator,
    op2: Operator,
    tol: float = QALMA_TOLERANCE,
    av_cache: Optional[Dict[Operator, complex]] = None,
    *,
    hermitian: bool = False,
) -> complex:
    """Compute the covariance scalar product for a product state.

    Parameters
    ----------
    rho:
        Product density operator defining the state.
    op1, op2:
        Operators whose covariance scalar product is computed.
    tol:
        Discard threshold forwarded to :class:`ErrorCummulator`.
    av_cache:
        Optional cache mapping operators to their expectation values under
        ``rho``, shared across calls.
    hermitian:
        If ``True``, both ``op1`` and ``op2`` are assumed Hermitian and the
        faster real-valued kernel :func:`_term_sp_cov_prod_h` is used.
        The return value is then guaranteed to be real (returned as
        ``float``).  If ``False`` (default), the general complex kernel
        :func:`_term_sp_cov_prod_g` is used.

    Returns
    -------
    complex
        The covariance scalar product :math:`\\langle op1, op2 \\rangle_\\rho`.
    """
    if av_cache is None:
        av_cache = {}

    term_sp: Callable = _term_sp_cov_prod_h if hermitian else _term_sp_cov_prod_g
    conjugate: bool = False

    terms_1 = op1.flat().terms if hasattr(op1, "terms") else (op1,)
    terms_2 = op2.flat().terms if hasattr(op2, "terms") else (op2,)

    if len(terms_2) < len(terms_1):
        if not hermitian:
            conjugate = True
        terms_1, terms_2 = terms_2, terms_1

    terms_norms_1 = compute_list_terms_with_norms(rho, terms_1)
    terms_norms_2 = compute_list_terms_with_norms(rho, terms_2)
    discard_check = ErrorCummulator(tol, len(terms_norms_1) * len(terms_norms_2))

    result: complex = 0.0
    m_1 = len(terms_norms_1) - 1
    m_2 = len(terms_norms_2) - 1
    for i, j in _cov_prod_sp_index_iterator(m_1, m_2):
        norm1, t1 = terms_norms_1[i]
        norm2, t2 = terms_norms_2[j]
        if discard_check.query(norm1 * norm2, 1):
            continue
        result += term_sp(rho, t1, t2, av_cache)

    return np.conj(result) if conjugate else result


def _compute_cov_prod_sp_h(
    rho: ProductDensityOperator,
    op1: Operator,
    op2: Operator,
    tol: float = QALMA_TOLERANCE,
    av_cache: Optional[Dict[Operator, complex]] = None,
) -> float:
    """Compute the covariance scalar product for two Hermitian operators.

    Convenience wrapper for :func:`_compute_cov_prod_sp` with
    ``hermitian=True``.
    """
    return _compute_cov_prod_sp(rho, op1, op2, tol, av_cache, hermitian=True)  # type: ignore[return-value]


def _compute_cov_prod_sp_g(
    rho: ProductDensityOperator,
    op1: Operator,
    op2: Operator,
    tol: float = QALMA_TOLERANCE,
    av_cache: Optional[Dict[Operator, complex]] = None,
) -> complex:
    """Compute the covariance scalar product for general (non-Hermitian) operators.

    Convenience wrapper for :func:`_compute_cov_prod_sp` with
    ``hermitian=False`` (the default).
    """
    return _compute_cov_prod_sp(rho, op1, op2, tol, av_cache, hermitian=False)
