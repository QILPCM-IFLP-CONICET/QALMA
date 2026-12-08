r"""Projections of operators onto the :math:`n`-body operators.

The projection :math:`\pi^{(n)}_\sigma` onto the operators that act on at most
:math:`n` sites is defined relative to a product reference state
:math:`\sigma=\bigotimes_i\sigma_i`: with :math:`P_i(A)=\mathrm{Tr}(\sigma_i A)\,1`
and :math:`Q_i=1-P_i`, it is :math:`\pi^{(n)}=\sum_{|T|\le n}Q_T\otimes
P_{S\setminus T}`. It only depends on the single-site states :math:`\sigma_i`:
the projection relative to a state that is not a product is the projection
relative to the product of its single-site marginals.

Each kind of term has one implementation:

* :class:`~qalma.operators.product.ProductOperator`: the expansion of
  :math:`\bigotimes_i(\langle Q_i\rangle + \delta Q_i)` up to :math:`n`
  fluctuations (``_project_product_operator``), with a closed formula for
  :math:`n=1` (``_project_product_operator_to_one_body``).
* :class:`~qalma.operators.block.BlockOperator`: inclusion-exclusion over the
  partial traces of the dense block (``_project_dense_block``), which does
  not expand the block into products of local operators.
* :class:`~qalma.operators.quadratic.QuadraticFormOperator`: its offset (for
  :math:`n=2`) or its expansion in products.
* Any other operator is converted to a dense block.

A sum is projected through arrays (``qalma.projections._dense_route``): its
dense blocks, and its products of up to ``DENSE_PRODUCT_MAX_SITES`` factors,
are collected as tensors keyed by their support, projected in batches, and
accumulated by support; the operators of the result are built once. The other
terms are projected one by one, as above.
"""

import logging
from functools import reduce
from itertools import combinations
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from qutip import Qobj as _Qobj

from qalma.operators import (
    LocalOperator,
    OneBodyOperator,
    Operator,
    ProductOperator,
    ScalarOperator,
    SumOperator,
)
from qalma.operators.arithmetic import iterable_to_operator
from qalma.operators.block import BlockOperator
from qalma.operators.quadratic import QuadraticFormOperator
from qalma.operators.states.basic import (
    DensityOperatorProtocol,
)
from qalma.operators.states.gibbs import (
    GibbsProductDensityOperator,
)
from qalma.operators.states.product import (
    ProductDensityOperator,
)
from qalma.operators.states.utils import (
    compute_operator_expectation_value,
)
from qalma.projections._dense_route import DenseAccumulator

logger = logging.getLogger(__name__)

# Alias: the type of the functions that project operators to a n-body sector, relative to a
# given reference state.
ProjectingOperatorFunction = Callable[
    [Operator, int, Optional[DensityOperatorProtocol]], Operator
]


__all__ = ["n_body_projection", "one_body_from_qutip_operator"]


def np_prod(a, initial=None):
    """
    Compute the product of the elements in a numpy array.

    Return the product of the elements of an array, times an initial value,
    if given, using numpy.

    If numpy fails, try with reduce. In particular, this happens if `a`
    is a numpy array with real values, and initial is a complex value.
    """
    try:
        return np.prod(a, initial=initial)
    except TypeError:
        pass
    if initial is not None:
        return reduce(lambda x, y: x * y, a, initial)
    return reduce(lambda x, y: x * y, a)


# ######################## Reference states ###########################


def _product_reference(
    sigma: Optional[DensityOperatorProtocol], sites=None
) -> Optional[ProductDensityOperator]:
    """Return the product state that defines the projection relative to ``sigma``.

    ``None`` (the maximally mixed state) and product states are returned as
    they are, and a :class:`GibbsProductDensityOperator` as its product state.
    For any other state, the result is the product of its single-site
    marginals on ``sites`` (all the sites of the system of ``sigma`` if
    ``None``); the other sites are maximally mixed, and do not matter for an
    operator that acts on ``sites``.
    """
    if sigma is None or isinstance(sigma, ProductDensityOperator):
        return sigma
    if isinstance(sigma, GibbsProductDensityOperator):
        return sigma.to_product_state()
    system = sigma.system
    if sites is None:
        sites = system.sites
    return ProductDensityOperator(
        {site: sigma.partial_trace(frozenset({site})).to_qutip() for site in sites},
        system=system,
    )


def _local_averages(
    sites_op: Dict[str, _Qobj], sigma: Optional[ProductDensityOperator]
) -> Dict[str, complex]:
    """Expectation values of the local factors ``sites_op`` in ``sigma``."""
    if sigma is None:
        return {site: op.tr() / op.dims[0][0] for site, op in sites_op.items()}
    rhos = sigma.site_factors
    return {
        site: ProductOperator._trace2(
            rhos[site], np.asarray(op.full(), dtype=np.complex128, order="C")
        )
        for site, op in sites_op.items()
    }


# ####### Product operators ##############


def _project_product_operator_to_one_body(
    full_operator: ProductOperator,
    sigma_ref: Optional[ProductDensityOperator] = None,
):
    r"""
    Project product operators onto one-body operators.

    Project a Product operator to the algebra of one-body operators,
    relative to the state `sigma_ref`:
    :math:`\pi^{(1)}(\prod_i Q_i)=\sum_i Q_i\prod_{j\neq i}\langle Q_j\rangle
    + (1-k)\prod_i\langle Q_i\rangle`.
    """
    system = full_operator.system
    prefactor = full_operator.prefactor
    if not prefactor:
        return ScalarOperator(0, system)

    sites_op = full_operator.site_factors_qutip
    n_sites = len(sites_op)
    if n_sites <= 1:
        return full_operator

    local_ops = tuple(LocalOperator(site, op, system) for site, op in sites_op.items())
    if sigma_ref is None:
        sigma_ref = ProductDensityOperator({}, system=system)
    local_av = compute_operator_expectation_value(local_ops, sigma_ref)
    zero_pos = [i for i, val in enumerate(local_av) if not val]
    if zero_pos:
        if len(zero_pos) > 1:
            return ScalarOperator(0, system)
        pos = zero_pos[0]

        prefactor = np_prod(tuple(u for u in local_av if u), initial=prefactor)
        return local_ops[pos] * prefactor
    # all the operators have a non-zero average
    prefactor = np_prod(local_av, initial=prefactor)
    terms = tuple(op * prefactor / op_av for op, op_av in zip(local_ops, local_av))
    return iterable_to_operator(terms, system) + prefactor * (1 - n_sites)


def _project_product_operator(
    full_operator: ProductOperator,
    n_max: int = 1,
    sigma: Optional[ProductDensityOperator] = None,
) -> Operator:
    r"""Project a product operator onto the n-body operators.

    Writing each factor as :math:`Q_i=\langle Q_i\rangle+\delta Q_i`, the
    projection keeps the terms of the expansion with at most ``n_max``
    fluctuations :math:`\delta Q_i`.

    ``sigma`` must be ``None`` (the maximally mixed state) or a product
    state; :func:`project_to_n_body_operator` reduces other states to the
    product of their marginals.
    """
    system = full_operator.system
    if n_max == 0:
        return ScalarOperator(
            compute_operator_expectation_value(full_operator, sigma), system
        )
    if n_max == 1:
        return _project_product_operator_to_one_body(full_operator, sigma)

    sites_op = full_operator.site_factors_qutip
    if len(sites_op) <= n_max:
        return full_operator

    prefactor = full_operator.prefactor
    if not prefactor:
        return ScalarOperator(0, system)

    averages = _local_averages(sites_op, sigma)
    fluct_op = {site: l_op - averages[site] for site, l_op in sites_op.items()}
    terms = []
    for n_factors in range(n_max + 1):
        for subcomb in combinations(sites_op, n_factors):
            num_factors = (val for site, val in averages.items() if site not in subcomb)
            term_prefactor = np_prod(num_factors, prefactor)
            if term_prefactor == 0:
                continue
            sub_site_ops = {site: fluct_op[site] for site in subcomb}
            terms.append(ProductOperator(sub_site_ops, term_prefactor, system))

    return iterable_to_operator(terms, system)


# ########################### Dense blocks  ###################


def _project_dense_block(
    full_operator: BlockOperator,
    n_max: int,
    sigma_ref: Optional[ProductDensityOperator],
) -> Operator:
    r"""Project a dense block onto the n-body sector relative to a product state.

    With :math:`P_i(A)=\mathrm{Tr}(\sigma_i A)\,1` and :math:`Q_i = 1-P_i`, the
    projection is :math:`\pi^{(n)}=\sum_{|T|\le n}Q_T\otimes P_{S\setminus T}`
    over the subsets :math:`T` of the support :math:`S` (:math:`|S|=k`). By
    inclusion-exclusion it is a combination of reductions,

    .. math::

        \pi^{(n)}X = \sum_{|U|\le n} c_{|U|}\,
        \mathrm{Tr}_{S\setminus U}[\sigma_{S\setminus U}X]\otimes 1,
        \qquad
        c_u = \sum_{t=u}^{n}\binom{k-u}{t-u}(-1)^{t-u},

    which avoids expanding the block into products of local operators. The
    reductions share their partial traces (see
    :mod:`qalma.projections._dense_route`).
    """
    accumulator = DenseAccumulator(
        full_operator.system, n_max, sigma_ref, full_operator.isherm
    )
    accumulator.add_term(full_operator, _no_fallback)
    return accumulator.build().simplify()


def _no_fallback(operator: Operator) -> Operator:
    """Fallback that is never needed for dense blocks."""
    raise TypeError(f"unexpected term of type {type(operator).__name__}.")


def _project_block_operator(
    full_operator: BlockOperator,
    n_max: int = 1,
    sigma: Optional[ProductDensityOperator] = None,
) -> Operator:
    """Project a dense block onto the n-body operators.

    ``sigma`` must be ``None`` (the maximally mixed state) or a product
    state; :func:`project_to_n_body_operator` reduces other states to the
    product of their marginals.
    """
    if n_max == 0:
        return ScalarOperator(
            compute_operator_expectation_value(full_operator, sigma),
            full_operator.system,
        )
    if len(full_operator.site_names) <= n_max:
        return full_operator
    return _project_dense_block(full_operator, n_max, sigma)


def _project_as_block(
    full_operator: Operator,
    n_max: int = 1,
    sigma: Optional[ProductDensityOperator] = None,
) -> Operator:
    """Project an operator of any other type through its dense block."""
    return _project_block_operator(full_operator.to_qutip_operator(), n_max, sigma)


# ########################### Quadratic forms  ###################


def project_quadraticform_operator_as_n_body_operator(
    operator, n_max: int = 1, sigma: Optional[ProductDensityOperator] = None
) -> Operator:
    """Project a quadratic form onto the n-body operators.

    For ``n_max=2`` only the offset can have terms beyond the two-body sector,
    so it is the only part that is projected. Otherwise, the quadratic form is
    expanded as a sum of products.
    """
    if n_max != 2:
        return project_to_n_body_operator(operator.as_sum_of_products(), n_max, sigma)
    offset = operator.offset
    if offset is None:
        return operator

    projected_offset = project_to_n_body_operator(offset, n_max, sigma)
    if projected_offset is offset:
        return operator
    return QuadraticFormOperator(
        operator.basis,
        operator.weights,
        operator.system,
        operator.linear_term,
        projected_offset,
    )


# General routines


def one_body_from_qutip_operator(
    operator: Union[Operator, _Qobj], sigma0: Optional[ProductDensityOperator] = None
) -> Operator:
    """
    Decompose qutip operators as a sum of scalar + one-body+remainder.

    Decompose a qutip operator as a sum of an scalar term, a one-body term
    and a remainder, with the one-body term and the remainder having zero mean
    regarding sigma0.

    Parameters
    ----------
    operator : Union[Operator, qutip.Qobj]
        the operator to be decomposed.
    sigma0 : DensityOperatorProtocol, optional
        A Density matrix. If None (default) it is assumed to be
        the maximally mixed state.

    Returns
    -------
    SumOperator
        A sum of a Scalar Operator (the expectation value of `operator`
       w.r.t `sigma0`), a LocalOperator and a BlockOperator.

    """
    if isinstance(operator, (ScalarOperator, OneBodyOperator, LocalOperator)):
        return operator

    if isinstance(operator, _Qobj):
        if sigma0 is None:
            operator = BlockOperator(operator)
            system = operator.system
        else:
            system = sigma0.system
            operator = BlockOperator(operator, system=system)
    else:
        system = operator.system

    if sigma0 is None:
        sigma0 = ProductDensityOperator({}, system=system)

    av = sigma0.expect(operator)
    scalar_term: ScalarOperator = ScalarOperator(av, system)
    one_body_term = project_to_n_body_operator(operator - av, 1, sigma0).simplify()

    # If the one_body_term is a SumOperator, but not a OneBodyOperator,
    # reduce it.
    if isinstance(one_body_term, SumOperator) and not isinstance(
        one_body_term, OneBodyOperator
    ):
        one_body_term = one_body_term.flat()
        local_terms: List[Operator] = []
        for term in one_body_term.terms:
            if isinstance(term, LocalOperator):
                local_terms.append(term)
            elif isinstance(term, ScalarOperator):
                local_terms.append(term)
            elif isinstance(term, OneBodyOperator):
                local_terms.extend(term.terms)
            else:
                raise TypeError(
                    (
                        f"Got an unexpected type {type(term)} "
                        "for a OneBodyOperator term."
                    )
                )
        one_body_term = OneBodyOperator(
            tuple(local_terms), system, one_body_term.isherm
        )

    remainder: Operator = (
        (operator - one_body_term - scalar_term).simplify().to_qutip_operator()
    )
    return iterable_to_operator(
        (scalar_term, one_body_term, remainder), system, isherm=operator.isherm
    )


def projection_method(
    operator: Operator, table: Optional[Dict[type, Callable]] = None
) -> Callable:
    """Return the n-body projection function for the type of ``operator``.

    The type hierarchy of the operator is searched, so that subclasses (such
    as :class:`~qalma.operators.pauli.PauliStringOperator`, a
    :class:`ProductOperator`) use the method of their base class. Operators
    of any other type are projected through their dense block.
    """
    table_dict = DISPATCH_PROJECTION_METHOD if table is None else table
    for cls in type(operator).__mro__:
        method = table_dict.get(cls)
        if method is not None:
            return method
    raise TypeError(f"No n-body projection method for {type(operator).__name__}.")


def _project_monomial(operator, n_max, sigma):
    """Apply the projection function specific for the given type of operator."""
    return projection_method(operator)(operator, n_max, sigma).simplify()


def project_sum_operator(
    full_operator: Operator,
    n_max: int,
    sigma: Optional[ProductDensityOperator] = None,
) -> Operator:
    """Project a sum operator.

    The terms are collected as dense arrays keyed by their support; the ones
    that act on more than ``n_max`` sites are projected in batches, and the
    operators of the result are built once (see
    :mod:`qalma.projections._dense_route`). Products with more than
    :data:`~qalma.projections._dense_route.DENSE_PRODUCT_MAX_SITES` factors,
    and terms of other types, are projected one by one.
    """
    terms_tuple: Tuple[Operator, ...] = full_operator.flat().terms
    if all(len(term.acts_over()) <= n_max for term in terms_tuple):
        return full_operator

    accumulator = DenseAccumulator(
        full_operator.system,
        n_max,
        sigma,
        all(term.isherm for term in terms_tuple),
    )

    def fallback(term: Operator) -> Operator:
        return _project_monomial(term, n_max, sigma)

    for term in terms_tuple:
        accumulator.add_term(term, fallback)
    return accumulator.build()


def project_to_n_body_operator(
    full_operator: Operator,
    n_max: int = 1,
    sigma: Optional[DensityOperatorProtocol] = None,
) -> Operator:
    r"""
    Project operators onto the n-body operator space.

    Approximate ``full_operator`` by a sum of terms that act on at most
    ``n_max`` sites, relative to the state ``sigma``:

    .. math::

        \pi^{(n)}_\sigma = \sum_{|T|\le n} Q_T\otimes P_{S\setminus T},
        \qquad P_i(A) = \mathrm{Tr}(\sigma_i A)\,1,\quad Q_i = 1 - P_i.

    Parameters
    ----------
    full_operator : Operator
        The operator to project.
    n_max : int, optional
        The maximum number of sites of the terms of the result. The default
        is 1. A negative value returns ``full_operator``.
    sigma : DensityOperatorProtocol, optional
        The reference state. ``None`` (the default) is the maximally mixed
        state.

    Returns
    -------
    Operator
        The projected operator. For ``n_max=0``, a :class:`ScalarOperator`.

    Notes
    -----
    The projection is meant for product reference states
    :math:`\sigma=\bigotimes_i\sigma_i`. Then it is the orthogonal projection
    onto the operators of at most ``n_max`` bodies with respect to the
    scalar products induced by :math:`\sigma` (covariance, Kubo-Mori), it
    preserves :math:`\mathrm{Tr}(\sigma A)`, and the cases ``n_max=0`` and
    ``n_max>=1`` agree.

    For a state that is not a product state the two cases differ:

    * for ``n_max>=1``, the result is the projection relative to the product
      of the single-site marginals of ``sigma`` on the sites where
      ``full_operator`` acts, :math:`\bar\sigma=\bigotimes_i\sigma_i`. It
      preserves :math:`\mathrm{Tr}(\bar\sigma A)`, but in general not
      :math:`\mathrm{Tr}(\sigma A)`;
    * for ``n_max=0``, the result is :math:`\langle A\rangle_\sigma`, the
      expectation value in ``sigma`` itself, which is the orthogonal
      projection onto the multiples of the identity.

    The orthogonal projection relative to a correlated state depends on its
    correlations, not only on its marginals. To compute it, build an
    :class:`~qalma.scalarprod.OperatorBasis` with the scalar product of that
    state (for instance :func:`~qalma.scalarprod.fetch_covar_scalar_product`)
    and use :meth:`~qalma.scalarprod.OperatorBasis.project_onto`.
    """
    if n_max < 0:
        return full_operator

    # Handle the trivial case
    if n_max == 0:
        system = full_operator.system
        return ScalarOperator(
            compute_operator_expectation_value(full_operator, sigma), system
        )

    # Special cases: the operator is already a one-body
    # operator.
    if isinstance(full_operator, (OneBodyOperator, LocalOperator)):
        return full_operator

    if sigma is not None and not isinstance(sigma, ProductDensityOperator):
        sigma = _product_reference(sigma, full_operator.acts_over())

    if isinstance(full_operator, SumOperator):
        return project_sum_operator(full_operator, n_max, sigma)

    return _project_monomial(full_operator, n_max, sigma)


n_body_projection = project_to_n_body_operator


DISPATCH_PROJECTION_METHOD: Dict[type, Callable] = {
    ScalarOperator: lambda x, y, z: x,
    ProductOperator: _project_product_operator,
    BlockOperator: _project_block_operator,
    QuadraticFormOperator: project_quadraticform_operator_as_n_body_operator,
    Operator: _project_as_block,
}
