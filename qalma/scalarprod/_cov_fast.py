r"""
Fast kernel for the covariance scalar product relative to a product state.

For a product state :math:`\sigma=\bigotimes_i\sigma_i` and operators
:math:`A=\sum_\alpha A_\alpha`, :math:`B=\sum_\beta B_\beta` given as sums of
terms, the covariance product is a sum over pairs of terms. When the supports
of :math:`A_\alpha` and :math:`B_\beta` are disjoint,
:math:`\langle A_\alpha^\dagger B_\beta\rangle =
\langle A_\alpha\rangle^* \langle B_\beta\rangle`, so

.. math::

    (A, B) = \sum_{\alpha\beta:\ \mathrm{overlapping}}
             \big[k(A_\alpha, B_\beta) - d(A_\alpha, B_\beta)\big]
             + D(A, B),

where :math:`k` is the kernel for one pair, :math:`d` its value for disjoint
supports (a product of means) and :math:`D(A,B)` the same expression with the
total means. Only pairs of terms with overlapping supports are visited, and
no operator is centered: the terms keep their structure.

Two kinds of terms are supported:

* *product* terms (:class:`LocalOperator`, :class:`ProductOperator`,
  :class:`ScalarOperator`): a pair of products is evaluated site by site,
  :math:`\prod_i \mathrm{Tr}[\sigma_i a_i b_i]`, without building any
  many-site matrix;
* *dense* terms (:class:`BlockOperator` acting on at most
  :data:`MAX_DENSE_SITES` sites): they are reduced onto the overlap,
  :math:`\mathrm{Tr}_{S\setminus O}[\sigma\,A]`, with NumPy tensor
  contractions; the reductions are cached. For a pair with at least one dense
  term, the kernel :math:`\mathrm{Tr}[\sigma_O A_O B_O]` is the dot product of
  two vectors that depend on one term each (the entries of
  :math:`\sigma_O A_O` and of :math:`B_O^T`), which are cached too: a pair
  costs one dot product instead of two matrix products and a trace.

The functions return ``None`` when some term is of another type, so that the
caller can fall back on the general implementation.

Unlike the general implementation, this kernel does not discard small
contributions: the result is exact up to round-off.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Set, Tuple, cast

import numpy as np
from numpy.typing import NDArray

from qalma.operators.basic import LocalOperator
from qalma.operators.block import BlockOperator
from qalma.operators.product import ProductOperator
from qalma.operators.states import ProductDensityOperator

#: Largest support (number of sites) of a dense term handled by the kernel.
MAX_DENSE_SITES = 6

#: The cache is cleared when it holds more entries than this.
#:
#: An entry is a term, a reduction, or one of the two vectors of a pair of
#: terms (see :meth:`DenseTermCache.left_vector`), so a dense term that meets
#: other terms on ``k`` different overlaps takes about ``3 k`` entries. Measured
#: with the scalar product of the square of the Heisenberg Hamiltonian of a
#: chain with itself (about ``N**2`` terms): 77 000 entries and 37 MB for
#: 40 sites, 123 000 entries and 58 MB for 50, 179 000 and 85 MB for 60. The
#: limit is reached at about 65 sites; beyond it the cache is cleared in the
#: middle of the product, which stays correct but recomputes what was cleared.
#: The memory is bounded by :data:`MAX_CACHE_BYTES`, that would be reached at
#: about 560 000 entries: to use many sites with operators of that kind, raise
#: this limit (``qalma.scalarprod._cov_fast.MAX_CACHE_ENTRIES = 500_000``; it is
#: read each time that an entry is added). The scalar products of sums of local
#: operators with a local perturbation, as in the time evolution, do not depend
#: on the size of the system.
MAX_CACHE_ENTRIES = 200_000

#: The cache is cleared when the arrays that it holds take more bytes than
#: this (256 MiB). The tensors of the dense terms take up to 64 KiB each, so
#: the number of entries alone does not bound the memory.
MAX_CACHE_BYTES = 256 * 1024**2


class _ProductTerm:
    """A product term: prefactor and local factors on its sites."""

    __slots__ = ("prefactor", "factors")

    def __init__(self, prefactor: complex, factors: Dict[str, NDArray]):
        self.prefactor = prefactor
        self.factors = factors


class _DenseTerm:
    """A dense term: tensor with row and column indices, one per site."""

    __slots__ = ("support", "tensor")

    def __init__(self, support: Tuple[str, ...], tensor: NDArray):
        self.support = support
        self.tensor = tensor


class DenseTermCache:
    """Cache of term representations, means and reductions for one product state.

    Entries are keyed by ``id(term)``; the cache keeps a reference to every
    term it stores, so that the ids remain unique while the entries exist.
    The cache is cleared as a whole when it exceeds ``MAX_CACHE_ENTRIES``
    entries or ``MAX_CACHE_BYTES`` bytes of arrays.
    """

    def __init__(self, rho: ProductDensityOperator):
        self.rho = rho
        self._local: Dict[str, NDArray] = {}
        self._terms: Dict[int, Tuple[object, object]] = {}
        self._means: Dict[int, complex] = {}
        self._reduced: Dict[Tuple[int, Tuple[str, ...]], NDArray] = {}
        self._left: Dict[Tuple[int, Tuple[str, ...], bool], NDArray] = {}
        self._right: Dict[Tuple[int, Tuple[str, ...]], NDArray] = {}
        self._blocks: Dict[Tuple[str, ...], NDArray] = {}
        self._sigma_flat: Dict[Tuple[str, ...], NDArray] = {}
        self._nbytes = 0

    @property
    def nbytes(self) -> int:
        """Bytes of the arrays of the terms and of the reductions in the cache."""
        return self._nbytes

    def clear(self):
        """Drop all the cached data."""
        self._terms.clear()
        self._means.clear()
        self._reduced.clear()
        self._left.clear()
        self._right.clear()
        self._nbytes = 0

    def _check_size(self, new_bytes: int = 0):
        """Clear the cache if adding ``new_bytes`` would exceed a limit."""
        entries = (
            len(self._terms) + len(self._reduced) + len(self._left) + len(self._right)
        )
        if entries > MAX_CACHE_ENTRIES or self._nbytes + new_bytes > MAX_CACHE_BYTES:
            self.clear()

    def sigma(self, site: str) -> NDArray:
        """Return the local density matrix of the reference state on ``site``."""
        try:
            return self._local[site]
        except KeyError:
            pass
        # The dense factors are read directly: building the ``Qobj`` of every
        # site (``site_factors_qutip``) costs more than the rest of the kernel
        # for sums of one-body terms.
        factors = self.rho.site_factors
        if site in factors:
            factor = factors[site]
            mat = np.asarray(
                factor.full() if hasattr(factor, "full") else factor, dtype=complex
            )
        else:
            dim = self.rho.system.dimensions[site]
            mat = np.eye(dim) / dim
        self._local[site] = mat
        return mat

    def term(self, term) -> Optional[object]:
        """Return the internal representation of ``term``, or None if unsupported."""
        key = id(term)
        try:
            return self._terms[key][1]
        except KeyError:
            pass
        rep = _make_representation(term)
        if rep is None:
            return None
        size = _representation_nbytes(rep)
        self._check_size(size)
        self._terms[key] = (term, rep)
        self._nbytes += size
        return rep

    def mean(self, term) -> complex:
        """Return ``<term>`` in the reference state."""
        key = id(term)
        try:
            return self._means[key]
        except KeyError:
            pass
        rep = self.term(term)
        if isinstance(rep, _ProductTerm):
            value = complex(rep.prefactor)
            for site, factor in rep.factors.items():
                value *= np.trace(self.sigma(site) @ factor)
        else:
            value = complex(self.reduce(term, ()).item())
        self._means[key] = value
        return value

    def reduce(self, term, overlap: Tuple[str, ...]) -> NDArray:
        r"""Return ``Tr_{S \ O}[sigma_{S \ O} term]`` as a matrix on ``overlap``.

        ``overlap`` is a sorted tuple of sites; the rows and columns of the
        result follow that order.
        """
        key = (id(term), overlap)
        try:
            return self._reduced[key]
        except KeyError:
            pass
        rep = self.term(term)
        if isinstance(rep, _ProductTerm):
            scalar = complex(rep.prefactor)
            matrix = np.ones((1, 1), dtype=complex)
            for site, factor in rep.factors.items():
                if site not in overlap:
                    scalar *= np.trace(self.sigma(site) @ factor)
            for site in overlap:
                local = rep.factors.get(site)
                if local is None:
                    local = np.eye(self.rho.system.dimensions[site])
                matrix = np.kron(matrix, local)
            result = scalar * matrix
        else:
            result = self._reduce_dense(cast(_DenseTerm, rep), overlap)
        self._check_size(result.nbytes)
        self._retain(term, rep)
        self._reduced[key] = result
        self._nbytes += result.nbytes
        return result

    def _retain(self, term, rep):
        """Keep a reference to ``term``, whose ``id`` is part of a new key.

        The size check that precedes a new entry may have cleared the cache,
        and with it the reference to the term: without it, the term could be
        freed and its ``id`` reused by another one.
        """
        key = id(term)
        if key not in self._terms:
            self._terms[key] = (term, rep)
            self._nbytes += _representation_nbytes(rep)

    def left_vector(self, term, overlap: Tuple[str, ...], hermitian: bool) -> NDArray:
        r"""Vector ``u`` such that ``u @ right_vector(b) = k(term, b)``.

        With :math:`A_O` the reduction of ``term`` onto ``overlap`` and
        :math:`\sigma_O` the reference state there, the entries of
        :math:`\sigma_O A_O` if ``hermitian``; otherwise those of
        :math:`(\sigma_O A_O^\dagger + A_O^\dagger \sigma_O)/2`.
        """
        key = (id(term), overlap, hermitian)
        try:
            return self._left[key]
        except KeyError:
            pass
        reduced = self.reduce(term, overlap)
        sigma = self.sigma_block(overlap)
        if hermitian:
            matrix = sigma @ reduced
        else:
            dagger = reduced.conj().T
            matrix = 0.5 * (sigma @ dagger + dagger @ sigma)
        vector = matrix.ravel()
        self._check_size(vector.nbytes)
        if id(term) not in self._terms:
            self._retain(term, self.term(term))
        self._left[key] = vector
        self._nbytes += vector.nbytes
        return vector

    def right_vector(self, term, overlap: Tuple[str, ...]) -> NDArray:
        """Entries of the transpose of the reduction of ``term`` onto ``overlap``."""
        key = (id(term), overlap)
        try:
            return self._right[key]
        except KeyError:
            pass
        vector = self.reduce(term, overlap).T.ravel()
        self._check_size(vector.nbytes)
        if id(term) not in self._terms:
            self._retain(term, self.term(term))
        self._right[key] = vector
        self._nbytes += vector.nbytes
        return vector

    def _reduce_dense(self, rep: _DenseTerm, overlap: Tuple[str, ...]) -> NDArray:
        r"""Reduce a dense term onto ``overlap`` in one step.

        With the axes of the tensor ordered as (kept rows, kept columns, rest
        rows, rest columns), the reduction is the product of a matrix by the
        entries of :math:`\sigma_R^T`, where :math:`\sigma_R` is the reference
        state on the rest of the sites:
        :math:`\mathrm{Tr}_R[\sigma_R A]_{ab} = \sum_{ij} A_{aibj}\,\sigma_{R,ji}`.
        This takes one matrix product, instead of one contraction per site.
        """
        tensor = rep.tensor
        support = rep.support
        n_sites = len(support)
        keep = [support.index(site) for site in overlap]
        rest = [pos for pos in range(n_sites) if support[pos] not in overlap]
        dim = 1
        for pos in keep:
            dim *= tensor.shape[pos]
        if not rest:
            order = keep + [n_sites + pos for pos in keep]
            return np.transpose(tensor, order).reshape(dim, dim)
        rest_sites = tuple(support[pos] for pos in rest)
        sigma_t = self._sigma_flat.get(rest_sites)
        if sigma_t is None:
            sigma_t = self.sigma_block(rest_sites).T.ravel()
            self._sigma_flat[rest_sites] = sigma_t
        order = (
            keep
            + [n_sites + pos for pos in keep]
            + rest
            + [n_sites + pos for pos in rest]
        )
        matrix = np.transpose(tensor, order).reshape(dim * dim, sigma_t.size)
        return (matrix @ sigma_t).reshape(dim, dim)

    def sigma_block(self, overlap: Tuple[str, ...]) -> NDArray:
        """Return the reference state on the sites of ``overlap`` (kron order).

        The blocks are cached: the overlaps of the terms of local operators
        are a few pairs and triples of sites, shared by many pairs of terms.
        """
        try:
            return self._blocks[overlap]
        except KeyError:
            pass
        matrix = np.ones((1, 1))
        for site in overlap:
            matrix = np.kron(matrix, self.sigma(site))
        self._blocks[overlap] = matrix
        return matrix


def _representation_nbytes(rep) -> int:
    """Bytes of the arrays of the representation of a term."""
    if isinstance(rep, _ProductTerm):
        return sum(factor.nbytes for factor in rep.factors.values())
    return cast(_DenseTerm, rep).tensor.nbytes


def _make_representation(term) -> Optional[object]:
    """Build the internal representation of a term, or None if unsupported."""
    if isinstance(term, LocalOperator):
        return _ProductTerm(1.0, {term.site: np.asarray(term.operator)})
    if isinstance(term, ProductOperator):
        factors = {
            site: np.asarray(
                factor.full() if hasattr(factor, "full") else factor, dtype=complex
            )
            for site, factor in term.site_factors.items()
        }
        return _ProductTerm(complex(term.prefactor), factors)
    if isinstance(term, BlockOperator):
        names = term.site_names
        if len(names) > MAX_DENSE_SITES:
            return None
        support = tuple(sorted(names, key=lambda name: names[name]))
        matrix = np.asarray(term.operator.full()) * term.prefactor
        dims = list(term.operator.dims[0])
        return _DenseTerm(support, matrix.reshape(dims + dims))
    return None


def _flat_terms(operator) -> Sequence:
    return operator.terms if hasattr(operator, "terms") else (operator,)


def _pair_value(cache, t_1, t_2, hermitian) -> complex:
    """Kernel ``k(t_1, t_2)`` for two product terms with overlapping supports."""
    rep_1, rep_2 = cache.term(t_1), cache.term(t_2)
    sites = set(rep_1.factors) | set(rep_2.factors)
    direct = complex(rep_1.prefactor * rep_2.prefactor)
    if hermitian:
        for site in sites:
            a = rep_1.factors.get(site)
            b = rep_2.factors.get(site)
            prod = b if a is None else (a if b is None else a @ b)
            direct *= np.trace(cache.sigma(site) @ prod)
        return complex(np.real(direct))
    direct = np.conj(rep_1.prefactor) * rep_2.prefactor
    reverse = direct
    for site in sites:
        a = rep_1.factors.get(site)
        b = rep_2.factors.get(site)
        sig = cache.sigma(site)
        a_dag = None if a is None else a.conj().T
        if a_dag is None:
            value = np.trace(sig @ b)
            direct *= value
            reverse *= value
        elif b is None:
            value = np.trace(sig @ a_dag)
            direct *= value
            reverse *= value
        else:
            direct *= np.trace(sig @ a_dag @ b)
            reverse *= np.trace(sig @ b @ a_dag)
    return 0.5 * (direct + reverse)


def fast_cov_prod_sp(
    rho, op_1, op_2, hermitian: bool, cache: Optional[DenseTermCache] = None
) -> Optional[complex]:
    """Covariance scalar product of ``op_1`` and ``op_2`` relative to ``rho``.

    Parameters
    ----------
    rho : ProductDensityOperator
        The reference product state.
    op_1, op_2 : Operator
        Flattened operators (sums of terms, or single terms).
    hermitian : bool
        If True, compute ``Re <op_1 op_2>`` (both operators Hermitian);
        otherwise ``<{op_1^dagger, op_2}>/2``.
    cache : DenseTermCache, optional
        Cache bound to ``rho``; a temporary one is used if not given.

    Returns
    -------
    complex or None
        The scalar product, or None if some term is not supported.
    """
    if cache is None or cache.rho is not rho:
        cache = DenseTermCache(rho)
    terms_1 = _flat_terms(op_1)
    terms_2 = _flat_terms(op_2)
    reps_1: List[object] = []
    reps_2: List[object] = []
    for term in terms_1:
        rep = cache.term(term)
        if rep is None:
            return None
        reps_1.append(rep)
    for term in terms_2:
        rep = cache.term(term)
        if rep is None:
            return None
        reps_2.append(rep)

    means_1 = [cache.mean(term) for term in terms_1]
    means_2 = [cache.mean(term) for term in terms_2]
    if hermitian:
        result = complex(np.real(sum(means_1) * sum(means_2)))
    else:
        result = np.conj(sum(means_1)) * sum(means_2)

    index: Dict[str, List[int]] = defaultdict(list)
    supports_2 = [_support(rep) for rep in reps_2]
    products_2 = [isinstance(rep, _ProductTerm) for rep in reps_2]
    for pos, support in enumerate(supports_2):
        for site in support:
            index[site].append(pos)

    left_vectors = cache._left  # pylint: disable=protected-access
    right_vectors = cache._right  # pylint: disable=protected-access
    for pos_1, term_1 in enumerate(terms_1):
        support_1 = _support(reps_1[pos_1])
        product_1 = isinstance(reps_1[pos_1], _ProductTerm)
        partners: Set[int] = set()
        for site in support_1:
            partners.update(index.get(site, ()))
        mean_1 = means_1[pos_1]
        id_1 = id(term_1)
        for pos_2 in partners:
            term_2 = terms_2[pos_2]
            if product_1 and products_2[pos_2]:
                value = _pair_value(cache, term_1, term_2, hermitian)
            else:
                overlap = tuple(sorted(support_1.intersection(supports_2[pos_2])))
                left = left_vectors.get((id_1, overlap, hermitian))
                if left is None:
                    left = cache.left_vector(term_1, overlap, hermitian)
                right = right_vectors.get((id(term_2), overlap))
                if right is None:
                    right = cache.right_vector(term_2, overlap)
                value = left @ right
            if hermitian:
                disjoint = np.real(mean_1 * means_2[pos_2])
            else:
                disjoint = np.conj(mean_1) * means_2[pos_2]
            result += value - disjoint
    return float(np.real(result)) if hermitian else complex(result)


def _support(rep) -> frozenset:
    if isinstance(rep, _ProductTerm):
        return frozenset(rep.factors)
    return frozenset(rep.support)
