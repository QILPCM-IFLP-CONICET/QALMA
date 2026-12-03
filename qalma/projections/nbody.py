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
"""

import logging
import math
import warnings
from functools import reduce
from itertools import combinations
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import qutip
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

logger = logging.getLogger(__name__)

# Alias: the type of the functions that project operators to a n-body sector, relative to a
# given reference state.
ProjectingOperatorFunction = Callable[
    [Operator, int, Optional[DensityOperatorProtocol]], Operator
]


__all__ = ["n_body_projection"]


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

    which avoids expanding the block into products of local operators.
    """
    system = full_operator.system
    names = full_operator.site_names
    support = sorted(names, key=lambda name: names[name])
    k = len(support)
    dims = list(full_operator.operator.dims[0])
    tensor = np.asarray(full_operator.operator.full()) * full_operator.prefactor
    tensor = tensor.reshape(dims + dims)
    factors = sigma_ref.site_factors if sigma_ref is not None else {}
    # ``None`` marks a maximally mixed site, reduced by a partial trace: it is
    # cheaper than the contraction, and it does not go through BLAS (for these
    # small tensors the BLAS call overhead dominates, and depends on the
    # library and the CPU).
    local: List[Optional[np.ndarray]] = []
    for pos, site in enumerate(support):
        rho = factors.get(site)
        if rho is not None:
            rho = np.asarray(rho)
            if np.array_equal(rho, np.eye(dims[pos]) / dims[pos]):
                rho = None
        local.append(rho)
    coefficients = [
        sum(
            float(math.comb(k - u, t - u)) * (-1) ** (t - u)
            for t in range(u, n_max + 1)
        )
        for u in range(n_max + 1)
    ]
    terms: List[Operator] = []
    for size in range(n_max + 1):
        coefficient = coefficients[size]
        if coefficient == 0:
            continue
        for kept in combinations(range(k), size):
            reduced: np.ndarray = tensor
            current = list(range(k))
            for pos in reversed(range(k)):
                if pos in kept:
                    continue
                axis = current.index(pos)
                n_sites = len(current)
                rho = local[pos]
                if rho is None:
                    reduced = (
                        np.trace(reduced, axis1=axis, axis2=n_sites + axis) / dims[pos]
                    )
                else:
                    reduced = np.tensordot(
                        reduced, rho.T, axes=([axis, n_sites + axis], [0, 1])
                    )
                current.pop(axis)
            if size == 0:
                terms.append(ScalarOperator(coefficient * complex(reduced), system))
                continue
            dim = int(np.prod([dims[pos] for pos in kept]))
            matrix = coefficient * reduced.reshape(dim, dim)
            if size == 1:
                terms.append(LocalOperator(support[kept[0]], matrix, system))
                continue
            sub_dims = [dims[pos] for pos in kept]
            terms.append(
                BlockOperator(
                    _Qobj(matrix, dims=[sub_dims, sub_dims]),
                    system,
                    names={support[pos]: idx for idx, pos in enumerate(kept)},
                )
            )
    return iterable_to_operator(terms, system).simplify()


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
    """Project a sum operator."""
    terms: List[Operator]
    system = full_operator.system
    terms_tuple: Tuple[Operator] = full_operator.flat().terms

    one_body_terms = []
    block_terms: Dict[Optional[frozenset], Operator] = {}

    def dispatch_term(t):
        """
        Dispatch term.

        If t is a nbody-term acting on not more than n_max sites, stores in
        the proper place and return True.

        Otherwise, return False.
        """
        if isinstance(t, OneBodyOperator):
            one_body_terms.append(t)
            return True
        acts_over_t = t.acts_over()
        n_body_sector = len(acts_over_t)
        if n_body_sector <= 1:
            one_body_terms.append(t)
            return True
        if n_body_sector <= n_max:
            if acts_over_t in block_terms:
                block_terms[acts_over_t] = (
                    block_terms[acts_over_t].to_qutip_operator() + t.to_qutip_operator()
                )
            else:
                block_terms[acts_over_t] = t
            return True
        return False

    non_dispatched_terms: Tuple[Operator, ...] = tuple(
        term for term in terms_tuple if not dispatch_term(term)
    )
    if not non_dispatched_terms:
        return full_operator

    # Process all the terms
    non_dispatched_terms = tuple(
        _project_monomial(term, n_max, sigma) for term in non_dispatched_terms
    )

    for term in non_dispatched_terms:
        if isinstance(term, (ScalarOperator, LocalOperator, OneBodyOperator)):
            one_body_terms.append(term)
        elif isinstance(term, SumOperator):
            for sub_term in term.terms:
                assert system.contains(sub_term.system)
                dispatch_term(sub_term)
        else:
            if not dispatch_term(term):
                raise TypeError(f"term of type {type(term)} could not be dispatched.")

    scalar = sum(
        term.prefactor for term in one_body_terms if isinstance(term, ScalarOperator)
    )
    proper_local_terms = tuple(
        (term for term in one_body_terms if not isinstance(term, ScalarOperator))
    )

    terms = list(block_terms.values())
    if scalar != 0:
        terms.append(ScalarOperator(scalar, system))
    if proper_local_terms:
        terms.append(sum(proper_local_terms).simplify())

    return iterable_to_operator(terms, system)


def project_to_n_body_operator(
    full_operator: Operator, n_max: int = 1, sigma=None
) -> Operator:
    """
    Project operators onto the n-body operator space.

    Approximate `operator` by a sum of (up to) n_max-body terms, relative to
    the state sigma. By default, `sigma` is the maximally mixed state.

    The projection only depends on the single-site marginals of ``sigma``: a
    state that is not a product state is replaced by the product of its
    marginals on the sites where ``full_operator`` acts. For ``n_max=0`` the
    result is the expectation value of ``full_operator`` in ``sigma``.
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


def project_operator_to_n_body(
    full_operator: Operator, n_max=2, sigma_ref=None
) -> Operator:
    """
    Project general operators onto the n-body operator space.

    .. deprecated:: 0.10
        Use :func:`~qalma.projections.n_body_projection`, which this function now calls.
    """
    warnings.warn(
        "project_operator_to_n_body is deprecated; use n_body_projection.",
        DeprecationWarning,
        stacklevel=2,
    )
    return project_to_n_body_operator(full_operator, n_max, sigma_ref)


def estimate_log_of_partial_trace(K0: _Qobj, local_sigmas, sites) -> _Qobj:
    """Estimate the log of the partial trace of K0 over the given sites.

    Parameters
    ----------
    K0 : Qobj
        The operator whose partial trace is estimated.
    local_sigmas : list of Qobj
        Local density operators for each site.
    sites : list of int
        Indices of sites to keep in the partial trace.

    Returns
    -------
    Qobj
        The estimated partial trace restricted to `sites`.
    """
    return (
        qutip.tensor(
            [
                qutip.qeye(dim) if i in sites else local_sigmas[i]
                for i, dim in enumerate(K0.dims[0])
            ]
        )
        * K0
    ).ptrace(sites)


def project_k_to_sep(K: _Qobj, maxit: int = 200) -> list:
    """Project a global K operator to a separable form via alternating optimization.

    Parameters
    ----------
    K : Qobj
        The global K operator to project.
    maxit : int, optional
        Maximum number of iterations. Default is 200.

    Returns
    -------
    list of Qobj
        List of local density operators representing the separable approximation.
    """

    from qutip import fidelity as _fidelity, jmat as _jmat

    from qalma.qutip_tools.tools import safe_exp_and_normalize

    length = len(K.dims[0])
    phis = 2 * np.random.rand(length, 3) - 1.0
    loc_ops = _jmat(0.5)
    local_Ks = [sum((c * op for c, op in zip(phi, loc_ops))) for phi in phis]
    local_sigmas = [safe_exp_and_normalize(-localK) for localK in local_Ks]
    for it in range(maxit):
        for i in range(len(local_sigmas)):
            new_local_K = estimate_log_of_partial_trace(K, local_sigmas, [i])
            local_Ks[i] = 0.3 * local_Ks[i] + 0.7 * new_local_K

        new_local_sigmas = [safe_exp_and_normalize(-localK) for localK in local_Ks]
        min_fid = min(
            _fidelity(old, new) for old, new in zip(local_sigmas, new_local_sigmas)
        )
        if min_fid > 0.995:
            logger.info("project_k_to_sep converged after %d iterations.", it)
            break
        local_sigmas = new_local_sigmas
    return local_sigmas


DISPATCH_PROJECTION_METHOD: Dict[type, Callable] = {
    ScalarOperator: lambda x, y, z: x,
    ProductOperator: _project_product_operator,
    BlockOperator: _project_block_operator,
    QuadraticFormOperator: project_quadraticform_operator_as_n_body_operator,
    Operator: _project_as_block,
}
