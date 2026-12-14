r"""Vectorized kernel for the variational product-state mean field.

The variational mean-field routines of :mod:`qalma.meanfield.variational`
minimize the free energy

.. math::

    F(\phi) = \mathrm{Tr}\left[\sigma_\phi\,(H + \ln \sigma_\phi)\right]

over the family of product states

.. math::

    \sigma_\phi = \bigotimes_i \rho_i, \qquad
    \rho_i = \frac{e^{-K_i}}{\mathrm{Tr}\,e^{-K_i}}, \qquad
    K_i = k_{0,i} + \sum_a \phi_a Q_{a,i},

where the :math:`Q_a` are Hermitian one-body generators and :math:`k_0` is a
fixed one-body term. Evaluating :math:`F` through the operator algebra of
:mod:`qalma.operators` spends most of the time creating and simplifying
Python objects, and the gradient has to be estimated by finite differences.

:class:`ProductStateKernel` extracts once the data of the problem as arrays
(the local matrices of the generators, and the blocks of :math:`H` as dense
tensors), and then evaluates :math:`F`, its gradient and Hessians with batched
:mod:`numpy` operations on the small local matrices only.

.. rubric:: Formulas

Let

.. math::

    R_{a,i} = \int_0^1 \rho_i^s\,
        \left(Q_{a,i} - \langle Q_{a,i}\rangle\right)\rho_i^{1-s}\,ds

be the Kubo-Mori response of :math:`\rho_i` to :math:`Q_{a,i}`, so that
:math:`\partial \rho_i / \partial \phi_a = -R_{a,i}`, and let
:math:`h_i = \partial \langle H \rangle / \partial \rho_i` be the mean-field
operator of site :math:`i`. :math:`\langle H\rangle` is multilinear in the
:math:`\rho_i`, so :math:`h_i` is obtained by contracting every block of
:math:`H` with the states of the other sites. Then

.. math::

    \frac{\partial F}{\partial \phi_a}
        = \sum_i \mathrm{Tr}\left[(K_i - h_i)\,R_{a,i}\right].

The matrix

.. math::

    G_{ab} = \sum_i \mathrm{Tr}\left[Q_{a,i} R_{b,i}\right]

is the Kubo-Mori covariance (the static susceptibility :math:`\chi^0` of the
mean-field state), and the *Gauss-Newton Hessian*

.. math::

    G_{ab} + \sum_{\mathrm{blocks}} \sum_{j \neq l}
        \langle B \rangle[R_{a,j}, R_{b,l}]

is the stability matrix of the static RPA, :math:`G(1 + VG)`, written in the
variables :math:`\phi` (here :math:`V` is the second derivative of
:math:`\langle H \rangle` with respect to the local averages). It is the exact
Hessian when :math:`K_i - h_i` is proportional to the identity, for instance at
the stationary points of the unrestricted family (one independent field for
each local operator of each site). For a restricted family with few fields it
differs from the exact Hessian by a term proportional to the residual
:math:`K_i - h_i`, so :meth:`ProductStateKernel.hessian` uses finite
differences of the analytic gradient instead.
"""

from __future__ import annotations

import copy
import math
import string
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, cast

import numpy as np
import scipy.sparse as _sparse
import scipy.sparse.linalg as _sparse_linalg

from qalma.operators import (
    BlockOperator,
    CouplingOperator,
    LocalOperator,
    OneBodyOperator,
    Operator,
    PauliSumOperator,
    ProductOperator,
    ScalarOperator,
    SumOperator,
    TensorProductOperator,
)
from qalma.operators.pauli import PauliStringOperator
from qalma.operators.quadratic import QuadraticFormOperator
from qalma.operators.quadratic.build import DEGENERACY_RTOL, count_with_degenerate
from qalma.settings import (
    QALMA_TOLERANCE,
    SPARSE_EIGENSOLVER_MAX_DENSITY,
    SPARSE_EIGENSOLVER_MIN_SIZE,
)

__all__ = ["ProductStateKernel", "SearchState", "UnsupportedOperatorError"]

# Letters used to index the rows and columns of the blocks. ``z`` is reserved
# for the batch index of the blocks of a group.
_INDEX_LETTERS = string.ascii_lowercase.replace("z", "")
# The dense tensor of a block has ``dim ** (2 * sites)`` entries.
_MAX_BLOCK_SITES = 6


class UnsupportedOperatorError(NotImplementedError):
    """The kernel cannot represent an operator of the problem."""


# ---------------------------------------------------------------------------
# Extraction of arrays from operators
# ---------------------------------------------------------------------------


@dataclass
class _Extraction:
    """Accumulator used to flatten an operator into dense blocks."""

    dimensions: Dict[str, int]
    site_index: Dict[str, int]
    blocks: List[Tuple[Tuple[int, ...], np.ndarray]] = field(default_factory=list)
    constant: complex = 0.0

    def index(self, site: str) -> int:
        """Return the position of ``site``, or fail if it is unknown."""
        try:
            return self.site_index[site]
        except KeyError as exc:
            raise UnsupportedOperatorError(
                f"The site {site!r} is not a site of the system."
            ) from exc


def _flatten(op: Operator, factor: complex, acc: _Extraction) -> None:
    """Flatten ``op`` into ``acc``.

    The operators are dispatched by their exact type: several types derive
    from :class:`~qalma.operators.ProductOperator` (scalars, Pauli strings,
    tensor products) with a different meaning of ``site_factors``.
    Pauli strings, Pauli sums and tensor products are flattened into dense
    blocks, like the plain products.
    """
    if type(op) is QuadraticFormOperator:
        _flatten(op.as_sum_of_products(), factor, acc)
    elif type(op) is CouplingOperator:
        for pair, matrix in op.pair_blocks():
            positions = tuple(acc.index(name) for name in pair)
            shape = [acc.dimensions[name] for name in pair] * 2
            acc.blocks.append((positions, factor * matrix.reshape(shape)))
    elif type(op) in (SumOperator, OneBodyOperator, PauliSumOperator):
        factor = factor * complex(op.prefactor)
        for term in cast(SumOperator, op).terms:
            _flatten(term, factor, acc)
    elif type(op) is ScalarOperator:
        acc.constant += factor * complex(op.prefactor)
    elif type(op) is LocalOperator:
        matrix = np.asarray(op.operator, dtype=complex)
        acc.blocks.append(
            ((acc.index(op.site),), factor * complex(op.prefactor) * matrix)
        )
    elif type(op) is BlockOperator:
        names = [name for name, _ in sorted(op.site_names.items(), key=_by_position)]
        sites = tuple(acc.index(name) for name in names)
        dims = [acc.dimensions[name] for name in names]
        tensor = np.asarray(op.operator.full(), dtype=complex).reshape(dims + dims)
        acc.blocks.append((sites, factor * complex(op.prefactor) * tensor))
    elif type(op) in (ProductOperator, PauliStringOperator, TensorProductOperator):
        op = cast(ProductOperator, op)
        names = list(op.site_factors)
        if not names:
            acc.constant += factor * complex(op.prefactor)
            return
        sites = tuple(acc.index(name) for name in names)
        dims = [acc.dimensions[name] for name in names]
        matrix = np.ones((1, 1), dtype=complex)
        for name in names:
            matrix = np.kron(matrix, np.asarray(op.site_factors[name], dtype=complex))
        acc.blocks.append(
            (sites, factor * complex(op.prefactor) * matrix.reshape(dims + dims))
        )
    else:
        raise UnsupportedOperatorError(
            f"Operators of type {type(op).__name__} are not supported by the kernel."
        )


def _by_position(item: Tuple[str, int]) -> int:
    """Sort key of the ``(site name, position)`` items of a block."""
    return item[1]


def _one_body_matrices(
    op: Optional[Operator], system_sites: Dict[str, int], dims: Dict[str, int]
) -> Dict[int, np.ndarray]:
    """Return the local matrices of a one-body operator (scalars are dropped).

    A multiple of the identity in the generator of a Gibbs state cancels with
    the normalization, so scalar terms are irrelevant here.
    """
    if op is None:
        return {}
    acc = _Extraction(dims, system_sites)
    _flatten(op, 1.0, acc)
    matrices: Dict[int, np.ndarray] = {}
    for sites, tensor in acc.blocks:
        if len(sites) != 1:
            raise UnsupportedOperatorError(
                "The generators and the linear term must be one-body operators."
            )
        matrices[sites[0]] = matrices.get(sites[0], 0) + tensor
    return matrices


# ---------------------------------------------------------------------------
# Containers
# ---------------------------------------------------------------------------


@dataclass
class _SiteGroup:
    """The sites that share the same local dimension."""

    dim: int
    sites: np.ndarray
    generators: np.ndarray  # (n_generators, n_sites, dim, dim)
    linear: np.ndarray  # (n_sites, dim, dim)


@dataclass
class _BlockGroup:
    """The blocks of H that act on sites with the same dimensions."""

    dims: Tuple[int, ...]
    tensors: np.ndarray  # (n_blocks, dims..., dims...)
    positions: List[np.ndarray]  # for each leg, position inside its site group


@dataclass
class _LocalState:
    """Quantities of the local states of a group of sites."""

    generator: np.ndarray  # K
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    populations: np.ndarray
    rho: np.ndarray
    neg_entropy: float
    response: Optional[np.ndarray] = None  # R, (n_generators, n_sites, dim, dim)
    mean_field: Optional[np.ndarray] = None  # h


@dataclass
class _Evaluation:
    """Everything computed at a given value of the parameters."""

    phi: np.ndarray
    groups: Dict[int, _LocalState]
    energy: float
    covariance: Optional[np.ndarray] = None


def _sparse_lowest_modes(matrix: np.ndarray, count: int):
    """The lowest eigenpairs of a symmetric matrix with a sparse eigensolver.

    Returns the eigenvalues in ascending order and the eigenvectors (columns),
    including all the negative eigenvalues that are not larger than the
    ``count``-th one plus the degeneracy tolerance of
    :func:`~qalma.operators.quadratic.build.count_with_degenerate`, or ``None``
    if the solver fails.

    The softest modes of a coupling matrix are typically a dense band of
    nearly degenerate eigenvalues, where plain Lanczos iteration converges
    slowly. The solver uses instead the shift-and-invert mode, with a shift
    slightly below the lowest eigenvalue (estimated with a few Lanczos steps):
    the matrix is sparse and almost banded, so its factorisation is cheap, and
    the lowest eigenvalues are then well separated. Lanczos may miss some
    copies of a degenerate eigenvalue, so the result is checked by deflation:
    the lowest eigenvalue left, once the vectors found are projected out, must
    not fall in the degeneracy window of the last mode kept.
    """
    size = matrix.shape[0]
    threshold = -0.5 * QALMA_TOLERANCE
    sparse = _sparse.csr_matrix(matrix)
    num = min(count + 8, size - 2)
    try:
        scale = float(abs(sparse).max()) if sparse.nnz else 1.0
        lowest = _sparse_linalg.eigsh(
            sparse, k=1, which="SA", tol=1e-2, return_eigenvectors=False
        )[0]
        # A Ritz value lies above the lowest eigenvalue, and within 1% of it (tol),
        # so the shift is below the lowest eigenvalue.
        shift = float(lowest) - 0.05 * abs(lowest) - 0.02 * scale
        shifted = (sparse - shift * _sparse.identity(size, format="csr")).tocsc()
        lu = _sparse_linalg.splu(shifted)
        inverse = _sparse_linalg.LinearOperator(
            shifted.shape, matvec=lu.solve, dtype=shifted.dtype
        )
        mus, vectors = _sparse_linalg.eigsh(
            sparse, k=num, sigma=shift, which="LM", OPinv=inverse
        )
        weights = np.asarray(mus)
        for _ in range(10):
            order = np.argsort(weights)
            weights, vectors = weights[order], vectors[:, order]
            ref = weights[min(count, len(weights)) - 1]
            limit = min(
                ref + max(QALMA_TOLERANCE, DEGENERACY_RTOL * abs(ref)), threshold
            )
            basis = vectors

            def deflated(x, basis=basis):
                x = x - basis @ (basis.T @ x)
                y = lu.solve(x)
                return y - basis @ (basis.T @ y)

            operator = _sparse_linalg.LinearOperator(
                sparse.shape, matvec=deflated, dtype=sparse.dtype
            )
            mu_extra, extra_v = _sparse_linalg.eigsh(operator, k=1, which="LA")
            extra_w = shift + 1.0 / mu_extra
            if extra_w[0] >= limit:
                return weights, vectors
            extra = extra_v - vectors @ (vectors.T @ extra_v)
            extra /= np.linalg.norm(extra, axis=0)
            weights = np.concatenate([weights, extra_w])
            vectors = np.concatenate([vectors, extra], axis=1)
    except (
        _sparse_linalg.ArpackError,
        _sparse_linalg.ArpackNoConvergence,
        RuntimeError,
    ):
        return None
    return None


def _softest_modes(matrix, count: Optional[int]):
    """Eigenvalues and eigenvectors of the negative modes of a quadratic form.

    ``matrix`` is a dense array or a :mod:`scipy.sparse` matrix. Returns the
    negative eigenvalues in ascending order with their eigenvectors as columns.
    When the matrix is large (``SPARSE_EIGENSOLVER_MIN_SIZE``), sparse (a
    fraction of non-zero entries not larger than
    ``SPARSE_EIGENSOLVER_MAX_DENSITY``) and only a few modes are required, a
    sparse eigensolver is used and only the lowest modes needed (``count``
    plus those degenerate with the last one) are returned; otherwise the
    matrix is diagonalised.
    """
    size = matrix.shape[0]
    if _sparse.issparse(matrix):
        density = matrix.nnz / max(size * size, 1)
    else:
        density = np.count_nonzero(matrix) / max(size * size, 1)
    if (
        count is not None
        and count > 0
        and size >= SPARSE_EIGENSOLVER_MIN_SIZE
        and density <= SPARSE_EIGENSOLVER_MAX_DENSITY
    ):
        result = _sparse_lowest_modes(matrix, count)
        if result is not None:
            weights, vectors = result
            keep = weights < -0.5 * QALMA_TOLERANCE
            return weights[keep], vectors[:, keep]
    dense = matrix.toarray() if _sparse.issparse(matrix) else matrix
    weights, vectors = np.linalg.eigh(dense)
    keep = weights < -0.5 * QALMA_TOLERANCE
    return weights[keep], vectors[:, keep]


def _gibbs_state(kmat: np.ndarray) -> _LocalState:
    """Return the Gibbs states ``exp(-K)/Z`` of a batch of generators."""
    kmat = 0.5 * (kmat + kmat.conj().swapaxes(-1, -2))
    evals, evecs = np.linalg.eigh(kmat)
    shifted = np.exp(-(evals - evals[:, :1]))
    norm = shifted.sum(axis=1, keepdims=True)
    pops = shifted / norm
    rho = (evecs * pops[:, None, :]) @ evecs.conj().swapaxes(-1, -2)
    # Tr[rho ln rho] = -sum_m p_m (e_m - e_min) - ln(norm)
    neg_entropy = -float((pops * (evals - evals[:, :1])).sum() + np.log(norm).sum())
    return _LocalState(kmat, evals, evecs, pops, rho, neg_entropy)


def _density_state(rho: np.ndarray) -> _LocalState:
    """Return the local-state data of a batch of density matrices.

    The generator is ``K = -log(rho)``, with populations below
    ``1e-300`` replaced by that value.
    """
    rho = 0.5 * (rho + rho.conj().swapaxes(-1, -2))
    pops, evecs = np.linalg.eigh(rho)
    pops = np.clip(pops, 1e-300, None)
    evals = -np.log(pops)
    neg_entropy = float((pops * np.log(pops)).sum())
    generator = (evecs * evals[:, None, :]) @ evecs.conj().swapaxes(-1, -2)
    return _LocalState(generator, evals, evecs, pops, rho, neg_entropy)


def _kubo_mori_response(state: _LocalState, ops: np.ndarray) -> np.ndarray:
    r"""Return the Kubo-Mori response of the local states to operators.

    :math:`R = \int_0^1 \rho^s (Q - \langle Q\rangle) \rho^{1-s} ds`, with
    ``ops`` of shape ``(n_ops, n_sites, d, d)``.
    """
    evals, evecs, pops = state.eigenvalues, state.eigenvectors, state.populations
    dim = evals.shape[-1]
    q_eig = evecs.conj().swapaxes(-1, -2) @ ops @ evecs
    # w_mn = (p_m - p_n) / (ln p_m - ln p_n) = int_0^1 p_m^s p_n^(1-s) ds,
    # written from the populations of the lowest-energy index so that
    # the exponentials never overflow.
    gap = np.abs(evals[:, None, :] - evals[:, :, None])
    ref = np.maximum(pops[:, :, None], pops[:, None, :])
    safe = np.where(gap > 0, gap, 1.0)
    weights = np.where(gap > 0, ref * (-np.expm1(-safe)) / safe, ref)
    mean = np.einsum("nm,anmm->an", pops, q_eig).real
    resp_eig = weights[None] * q_eig
    diag = np.arange(dim)
    resp_eig[..., diag, diag] -= mean[..., None] * pops[None]
    return evecs @ resp_eig @ evecs.conj().swapaxes(-1, -2)


def _hs_basis(dim: int) -> np.ndarray:
    """Return a Hilbert-Schmidt orthonormal basis of the Hermitian matrices.

    The array has shape ``(dim**2, dim, dim)``. The first element is
    ``1/sqrt(dim)`` and the others are traceless.
    """
    mats = [np.eye(dim, dtype=complex) / np.sqrt(dim)]
    for a in range(dim):
        for b in range(a + 1, dim):
            sym = np.zeros((dim, dim), dtype=complex)
            sym[a, b] = sym[b, a] = 1 / np.sqrt(2)
            mats.append(sym)
            asym = np.zeros((dim, dim), dtype=complex)
            asym[a, b], asym[b, a] = -1j / np.sqrt(2), 1j / np.sqrt(2)
            mats.append(asym)
    for level in range(1, dim):
        diag = np.zeros((dim, dim), dtype=complex)
        diag[np.arange(level), np.arange(level)] = 1.0
        diag[level, level] = -level
        mats.append(diag / np.sqrt(level * (level + 1)))
    return np.array(mats)


def _basis_coefficients(tensors: np.ndarray, bases: Sequence[np.ndarray]) -> np.ndarray:
    """Return ``Tr[E_m A]`` on every leg of a batch of tensors.

    ``tensors`` has shape ``(n_blocks, r_1..r_k, c_1..c_k)`` and the result
    ``(n_blocks, m_1..m_k)``.
    """
    legs = len(bases)
    perm = [0]
    for j in range(legs):
        perm += [1 + j, 1 + legs + j]
    coeffs = np.transpose(tensors, perm)  # (n_blocks, r1, c1, r2, c2, ...)
    for j in range(legs):
        # Contract (r_j, c_j) with E[m, c, r]; the new axis goes last.
        coeffs = np.tensordot(coeffs, bases[j], axes=([1, 2], [2, 1]))
    return coeffs


def _center_coefficients(
    coeffs: np.ndarray, averages: Sequence[np.ndarray], dims: Sequence[int]
) -> np.ndarray:
    """Change to the basis of operators centered in the reference state.

    With ``F_0 = E_0`` and ``F_m = E_m - <E_m>``, the coefficients change by
    ``c_0 -> c_0 + sqrt(d) sum_m c_m <E_m>``. ``averages[j]`` has shape
    ``(n_blocks, d_j**2 - 1)``.
    """
    out = coeffs
    for j, dim in enumerate(dims):
        n_blocks = out.shape[0]
        affine = np.zeros((n_blocks, dim * dim, dim * dim))
        affine[:, np.arange(dim * dim), np.arange(dim * dim)] = 1.0
        affine[:, 0, 1:] = np.sqrt(dim) * averages[j]
        out = np.moveaxis(out, 1 + j, -1)
        out = np.einsum("bmn,b...n->b...m", affine, out)
        out = np.moveaxis(out, -1, 1 + j)
    return out


@dataclass
class SearchState:
    """A product state prepared for the damped self-consistent search.

    It keeps the diagonalization of the local states and their free energy,
    so that consecutive steps of
    :meth:`ProductStateKernel.search_step` do not compute them again.
    Create it with :meth:`ProductStateKernel.search_state`.
    """

    groups: Dict[int, _LocalState]
    free_energy: float


# ---------------------------------------------------------------------------
# The kernel
# ---------------------------------------------------------------------------


class ProductStateKernel:
    r"""Free energy, gradient and Hessians of a family of product states.

    Parameters
    ----------
    dims : sequence of int
        Local dimension of each site.
    blocks : sequence of (tuple of int, numpy.ndarray)
        The terms of :math:`H`. Each term is a tuple with the indices of the
        sites on which it acts and a dense tensor of shape
        ``(d_1, ..., d_k, d_1, ..., d_k)``, where ``d_j`` are the dimensions
        of those sites. The tensor is the matrix of the term in the order
        ``(rows, columns)``. Terms with the same sites are added up, and the
        non-Hermitian part is discarded (only the real part of
        :math:`\langle H \rangle` enters the free energy).
    constant : float
        Constant term of :math:`H`.
    generators : sequence of dict
        The Hermitian one-body generators :math:`Q_a`. Each one is a dict
        that maps the index of a site to its local matrix.
    linear : dict, optional
        The fixed one-body term :math:`k_0`, with the same format.

    Notes
    -----
    Use :meth:`from_operators` to build a kernel from
    :class:`~qalma.operators.Operator` objects.
    """

    def __init__(
        self,
        dims: Sequence[int],
        blocks: Sequence[Tuple[Tuple[int, ...], np.ndarray]],
        constant: complex,
        generators: Sequence[Dict[int, np.ndarray]],
        linear: Optional[Dict[int, np.ndarray]] = None,
    ):
        self.n_generators = len(generators)
        self.constant = float(np.real(constant))
        self._n_sites = len(dims)
        self._dims = [int(d) for d in dims]
        self._cache: Optional[_Evaluation] = None
        self._site_groups: Dict[int, _SiteGroup] = {}
        self._where: Dict[int, Tuple[int, int]] = {}
        self._build_site_groups(dims, generators, linear or {})
        self._block_groups: List[_BlockGroup] = []
        self._build_block_groups(dims, blocks)

    def _build_site_groups(
        self,
        dims: Sequence[int],
        generators: Sequence[Dict[int, np.ndarray]],
        linear: Dict[int, np.ndarray],
    ) -> None:
        """Group the sites by local dimension and store the local matrices."""
        for dim in sorted(set(dims)):
            sites = np.array([i for i, d in enumerate(dims) if d == dim])
            self._site_groups[dim] = _SiteGroup(
                dim,
                sites,
                np.zeros((self.n_generators, len(sites), dim, dim), dtype=complex),
                np.zeros((len(sites), dim, dim), dtype=complex),
            )
            for pos, site in enumerate(sites):
                self._where[int(site)] = (dim, pos)

        def _place(site: int, matrix: np.ndarray) -> Tuple[_SiteGroup, int]:
            if site not in self._where:
                raise ValueError(f"Unknown site {site}.")
            dim, pos = self._where[site]
            if matrix.shape != (dim, dim):
                raise ValueError(
                    f"Matrix of shape {matrix.shape} on site {site} (dimension {dim})."
                )
            return self._site_groups[dim], pos

        for a, generator in enumerate(generators):
            for site, matrix in generator.items():
                group, pos = _place(site, np.asarray(matrix))
                group.generators[a, pos] += matrix
        for site, matrix in linear.items():
            group, pos = _place(site, np.asarray(matrix))
            group.linear[pos] += matrix

    def _build_block_groups(
        self,
        dims: Sequence[int],
        blocks: Sequence[Tuple[Tuple[int, ...], np.ndarray]],
    ) -> None:
        """Merge, hermitize and group the blocks of H by dimensions."""
        merged: Dict[Tuple[int, ...], np.ndarray] = {}
        for sites, tensor in blocks:
            sites = tuple(int(s) for s in sites)
            legs = len(sites)
            if legs == 0:
                raise ValueError("A block must act on at least one site.")
            if legs > _MAX_BLOCK_SITES:
                raise UnsupportedOperatorError(
                    f"Blocks of more than {_MAX_BLOCK_SITES} sites "
                    "are not supported by the kernel."
                )
            if len(set(sites)) != legs:
                raise ValueError(f"Repeated sites in the block {sites}.")
            shape = tuple(dims[s] for s in sites) * 2
            tensor = np.asarray(tensor, dtype=complex)
            if tensor.shape != shape:
                raise ValueError(
                    f"The tensor of the block {sites} has shape {tensor.shape}, "
                    f"expected {shape}."
                )
            merged[sites] = merged.get(sites, 0) + tensor
        by_dims: Dict[Tuple[int, ...], List[Tuple[Tuple[int, ...], np.ndarray]]]
        by_dims = defaultdict(list)
        for sites, tensor in merged.items():
            legs = len(sites)
            swap = tuple(range(legs, 2 * legs)) + tuple(range(legs))
            tensor = 0.5 * (tensor + np.conj(np.transpose(tensor, swap)))
            by_dims[tuple(dims[s] for s in sites)].append((sites, tensor))
        for block_dims, items in by_dims.items():
            self._block_groups.append(
                _BlockGroup(
                    block_dims,
                    np.stack([tensor for _, tensor in items]),
                    [
                        np.array([self._where[sites[j]][1] for sites, _ in items])
                        for j in range(len(block_dims))
                    ],
                )
            )

    @classmethod
    def from_operators(
        cls,
        ham: Operator,
        generators: Sequence[Operator],
        linear_term: Optional[Operator] = None,
    ) -> "ProductStateKernel":
        """Build the kernel from operators.

        Parameters
        ----------
        ham : Operator
            The generator :math:`H` of the target Gibbs state
            :math:`e^{-H}/Z`.
        generators : sequence of Operator
            The one-body generators :math:`Q_a`.
        linear_term : Operator, optional
            The fixed one-body term :math:`k_0`.

        Returns
        -------
        ProductStateKernel

        Raises
        ------
        UnsupportedOperatorError
            If ``ham``, a generator or the linear term has a type that the
            kernel cannot flatten (for instance a block of more than six
            sites), or the generators are not one-body operators.
        """
        system = ham.system
        sites = list(system.sites)
        site_index = {name: pos for pos, name in enumerate(sites)}
        dimensions = dict(system.dimensions)
        acc = _Extraction(dimensions, site_index)
        _flatten(ham, 1.0, acc)
        return cls(
            [dimensions[name] for name in sites],
            acc.blocks,
            acc.constant,
            [_one_body_matrices(gen, site_index, dimensions) for gen in generators],
            _one_body_matrices(linear_term, site_index, dimensions),
        )

    # ------------------------------------------------------------------
    # Local states
    # ------------------------------------------------------------------
    def _evaluate(self, phi: np.ndarray) -> _Evaluation:
        """Diagonalize the local generators and compute F's ingredients."""
        phi = np.ascontiguousarray(phi, dtype=float)
        if phi.shape != (self.n_generators,):
            raise ValueError(
                f"Expected {self.n_generators} parameters, got shape {phi.shape}."
            )
        cache = self._cache
        if cache is not None and np.array_equal(cache.phi, phi):
            return cache
        groups: Dict[int, _LocalState] = {}
        for dim, group in self._site_groups.items():
            kmat = group.linear + np.einsum("a,anij->nij", phi, group.generators)
            groups[dim] = _gibbs_state(kmat)
        evaluation = _Evaluation(phi, groups, self._energy(groups))
        self._cache = evaluation
        return evaluation

    @staticmethod
    def _legs(block: _BlockGroup, groups: Dict[int, _LocalState]) -> List[np.ndarray]:
        """States of every leg of the blocks of a group: ``(n_blocks, d, d)``."""
        return [
            groups[block.dims[j]].rho[block.positions[j]]
            for j in range(len(block.dims))
        ]

    def _energy(self, groups: Dict[int, _LocalState]) -> float:
        """Return the expectation value of H in the product state."""
        energy = self.constant
        for block in self._block_groups:
            legs = len(block.dims)
            rows, cols = _INDEX_LETTERS[:legs], _INDEX_LETTERS[legs : 2 * legs]
            subscripts = ",".join(
                ["z" + rows + cols] + ["z" + cols[j] + rows[j] for j in range(legs)]
            )
            energy += float(
                np.einsum(
                    subscripts + "->z", block.tensors, *self._legs(block, groups)
                ).real.sum()
            )
        return energy

    def _mean_fields(self, groups: Dict[int, _LocalState]) -> Dict[int, np.ndarray]:
        """Return the mean-field operators ``h_i`` of the states ``groups``.

        ``h_i`` is the partial expectation value of H in the states of all the
        sites other than ``i``.
        """
        fields = {dim: np.zeros_like(state.rho) for dim, state in groups.items()}
        for block in self._block_groups:
            legs = len(block.dims)
            rows, cols = _INDEX_LETTERS[:legs], _INDEX_LETTERS[legs : 2 * legs]
            rho_sub = ["z" + cols[j] + rows[j] for j in range(legs)]
            states = self._legs(block, groups)
            for j in range(legs):
                others = [m for m in range(legs) if m != j]
                subscripts = ",".join(
                    ["z" + rows + cols] + [rho_sub[m] for m in others]
                )
                contracted = np.einsum(
                    subscripts + "->z" + rows[j] + cols[j],
                    block.tensors,
                    *[states[m] for m in others],
                )
                np.add.at(fields[block.dims[j]], block.positions[j], contracted)
        return fields

    def _responses(self, evaluation: _Evaluation) -> None:
        """Compute R, the mean-field operators h and the covariance G."""
        if evaluation.covariance is not None:
            return
        groups = evaluation.groups
        covariance = np.zeros((self.n_generators, self.n_generators))
        for dim, site_group in self._site_groups.items():
            state = groups[dim]
            state.response = _kubo_mori_response(state, site_group.generators)
            covariance += np.einsum(
                "anij,bnji->ab", site_group.generators, state.response
            ).real
        fields = self._mean_fields(groups)
        for dim, state in groups.items():
            state.mean_field = fields[dim]
        evaluation.covariance = covariance

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def free_energy(self, phi: np.ndarray) -> float:
        r"""Return :math:`F = \mathrm{Tr}[\sigma (H + \ln\sigma)]`.

        Parameters
        ----------
        phi : numpy.ndarray
            The parameters :math:`\phi_a`.

        Returns
        -------
        float
            The free energy of the product state :math:`\sigma_\phi`.
        """
        evaluation = self._evaluate(phi)
        return evaluation.energy + sum(
            state.neg_entropy for state in evaluation.groups.values()
        )

    def gradient(self, phi: np.ndarray) -> np.ndarray:
        r"""Return the gradient :math:`\partial F / \partial \phi_a`.

        Parameters
        ----------
        phi : numpy.ndarray
            The parameters :math:`\phi_a`.

        Returns
        -------
        numpy.ndarray
            The gradient, :math:`\sum_i \mathrm{Tr}[(K_i - h_i) R_{a,i}]`.
        """
        evaluation = self._evaluate(phi)
        self._responses(evaluation)
        grad = np.zeros(self.n_generators)
        for state in evaluation.groups.values():
            assert state.response is not None and state.mean_field is not None
            grad += np.einsum(
                "nij,anji->a", state.generator - state.mean_field, state.response
            ).real
        return grad

    def covariance(self, phi: np.ndarray) -> np.ndarray:
        r"""Return the Kubo-Mori covariance matrix of the generators.

        Parameters
        ----------
        phi : numpy.ndarray
            The parameters :math:`\phi_a`.

        Returns
        -------
        numpy.ndarray
            :math:`G_{ab} = \sum_i \mathrm{Tr}[Q_{a,i} R_{b,i}]`, the sum
            over the sites of the connected Kubo-Mori scalar product of the
            generators in the local states.
        """
        evaluation = self._evaluate(phi)
        self._responses(evaluation)
        assert evaluation.covariance is not None
        return evaluation.covariance.copy()

    def gauss_newton_hessian(self, phi: np.ndarray) -> np.ndarray:
        r"""Return the Gauss-Newton (static RPA) Hessian.

        Parameters
        ----------
        phi : numpy.ndarray
            The parameters :math:`\phi_a`.

        Returns
        -------
        numpy.ndarray
            The matrix :math:`G + W`, where :math:`W` collects the second
            derivatives of :math:`\langle H \rangle` along the responses
            :math:`R_a`. It is the exact Hessian when :meth:`residual_norm`
            vanishes, and otherwise it neglects a term proportional to the
            residual.
        """
        evaluation = self._evaluate(phi)
        self._responses(evaluation)
        assert evaluation.covariance is not None
        hess = evaluation.covariance.copy()
        for block in self._block_groups:
            legs = len(block.dims)
            if legs < 2:
                continue
            rows, cols = _INDEX_LETTERS[:legs], _INDEX_LETTERS[legs : 2 * legs]
            states = self._legs(block, evaluation.groups)
            responses = []
            for j in range(legs):
                resp = evaluation.groups[block.dims[j]].response
                assert resp is not None
                responses.append(resp[:, block.positions[j]])
            for leg_a in range(legs):
                for leg_b in range(legs):
                    if leg_a == leg_b:
                        continue
                    others = [m for m in range(legs) if m not in (leg_a, leg_b)]
                    subscripts = (
                        ",".join(
                            ["z" + rows + cols]
                            + [
                                "Nz" + cols[leg_a] + rows[leg_a],
                                "Mz" + cols[leg_b] + rows[leg_b],
                            ]
                            + ["z" + cols[m] + rows[m] for m in others]
                        )
                        + "->NM"
                    )
                    hess += np.einsum(
                        subscripts,
                        block.tensors,
                        responses[leg_a],
                        responses[leg_b],
                        *[states[m] for m in others],
                    ).real
        return 0.5 * (hess + hess.T)

    def hessian(self, phi: np.ndarray, step: float = 1e-6) -> np.ndarray:
        r"""Return the Hessian of F, by central differences of the gradient.

        The cost is ``2 * n_generators`` evaluations of the (cheap) analytic
        gradient.

        Parameters
        ----------
        phi : numpy.ndarray
            The parameters :math:`\phi_a`.
        step : float, optional
            Step of the finite differences. The default is ``1e-6``.

        Returns
        -------
        numpy.ndarray
            The symmetric matrix :math:`\partial^2 F / \partial\phi_a
            \partial\phi_b`.
        """
        phi = np.asarray(phi, dtype=float)
        hess = np.zeros((self.n_generators, self.n_generators))
        for a in range(self.n_generators):
            shift = np.zeros(self.n_generators)
            shift[a] = step
            hess[:, a] = (self.gradient(phi + shift) - self.gradient(phi - shift)) / (
                2 * step
            )
        return 0.5 * (hess + hess.T)

    def residual_norm(self, phi: np.ndarray) -> float:
        r"""Return the norm of the traceless part of :math:`K_i - h_i`.

        It vanishes at the stationary points of the unrestricted family, where
        the local states are the self-consistent mean-field states
        :math:`\rho_i \propto e^{-h_i}`.

        Parameters
        ----------
        phi : numpy.ndarray
            The parameters :math:`\phi_a`.

        Returns
        -------
        float
            The Frobenius norm of the residuals of all the sites.
        """
        evaluation = self._evaluate(phi)
        self._responses(evaluation)
        total = 0.0
        for state in evaluation.groups.values():
            assert state.mean_field is not None
            resid = state.generator - state.mean_field
            dim = resid.shape[-1]
            trace = np.trace(resid, axis1=-2, axis2=-1) / dim
            resid = resid - trace[:, None, None] * np.eye(dim)
            total += float(np.sum(np.abs(resid) ** 2))
        return total**0.5

    def local_states(self, phi: np.ndarray) -> List[np.ndarray]:
        r"""Return the local density matrices of the product state.

        Parameters
        ----------
        phi : numpy.ndarray
            The parameters :math:`\phi_a`.

        Returns
        -------
        list of numpy.ndarray
            The matrix :math:`\rho_i` of each site, in the order of ``dims``.
        """
        evaluation = self._evaluate(phi)
        states: List[Optional[np.ndarray]] = [None] * self._n_sites
        for dim, group in self._site_groups.items():
            for pos, site in enumerate(group.sites):
                states[int(site)] = evaluation.groups[dim].rho[pos]
        return [state for state in states if state is not None]

    # ------------------------------------------------------------------
    # Product states given by their local density matrices
    # ------------------------------------------------------------------
    @property
    def max_block_size(self) -> int:
        """Return the number of sites of the largest term of H."""
        return max((len(block.dims) for block in self._block_groups), default=0)

    def _groups_from_states(
        self, rhos: Sequence[np.ndarray], gibbs: bool = False
    ) -> Dict[int, _LocalState]:
        """Group the local matrices (states, or generators if ``gibbs``)."""
        if len(rhos) != self._n_sites:
            raise ValueError(
                f"Expected {self._n_sites} local matrices, got {len(rhos)}."
            )
        builder = _gibbs_state if gibbs else _density_state
        return {
            dim: builder(
                np.stack(
                    [np.asarray(rhos[int(site)], dtype=complex) for site in group.sites]
                )
            )
            for dim, group in self._site_groups.items()
        }

    def _states_list(self, groups: Dict[int, _LocalState]) -> List[np.ndarray]:
        """Return the local states in the order of the sites."""
        states: List[Optional[np.ndarray]] = [None] * self._n_sites
        for dim, group in self._site_groups.items():
            for pos, site in enumerate(group.sites):
                states[int(site)] = groups[dim].rho[pos]
        return cast(List[np.ndarray], states)

    def _matrices_list(self, arrays: Dict[int, np.ndarray]) -> List[np.ndarray]:
        """Return the local matrices in the order of the sites."""
        out: List[Optional[np.ndarray]] = [None] * self._n_sites
        for dim, group in self._site_groups.items():
            for pos, site in enumerate(group.sites):
                out[int(site)] = arrays[dim][pos]
        return cast(List[np.ndarray], out)

    def free_energy_of_states(self, rhos: Sequence[np.ndarray]) -> float:
        r"""Return :math:`F = \mathrm{Tr}[\sigma (H + \ln\sigma)]` of a product state.

        Parameters
        ----------
        rhos : sequence of numpy.ndarray
            The local density matrices :math:`\rho_i`, in the order of the
            sites.

        Returns
        -------
        float
            The free energy of :math:`\sigma = \otimes_i \rho_i`.
        """
        groups = self._groups_from_states(rhos)
        return self._energy(groups) + sum(
            state.neg_entropy for state in groups.values()
        )

    def self_consistent_update(self, rhos: Sequence[np.ndarray]) -> List[np.ndarray]:
        r"""Perform a self-consistent mean-field step.

        The new local states are :math:`\rho_i' \propto e^{-h_i}`, where
        :math:`h_i` is the mean-field operator of :math:`H` in the states
        ``rhos``. It is the one-body projection of :math:`H` relative to
        :math:`\sigma`, exponentiated.

        Parameters
        ----------
        rhos : sequence of numpy.ndarray
            The local density matrices :math:`\rho_i`.

        Returns
        -------
        list of numpy.ndarray
            The new local density matrices.
        """
        groups = self._groups_from_states(rhos)
        fields = self._mean_fields(groups)
        new_groups = {dim: _gibbs_state(field) for dim, field in fields.items()}
        return self._states_list(new_groups)

    def search_state(
        self,
        rhos: Sequence[np.ndarray],
        generators: Optional[Sequence[np.ndarray]] = None,
    ) -> SearchState:
        r"""Prepare a product state for :meth:`search_step`.

        Parameters
        ----------
        rhos : sequence of numpy.ndarray
            The local density matrices :math:`\rho_i`.
        generators : sequence of numpy.ndarray, optional
            The matrices :math:`K_i` of the states. By default,
            :math:`-\ln\rho_i`.

        Returns
        -------
        SearchState
            The state, with its free energy.
        """
        groups = self._groups_from_states(rhos)
        if generators is not None:
            for dim, state in groups.items():
                state.generator = np.stack(
                    [
                        np.asarray(generators[int(site)], dtype=complex)
                        for site in self._site_groups[dim].sites
                    ]
                )
        free_energy = self._energy(groups) + sum(
            state.neg_entropy for state in groups.values()
        )
        return SearchState(groups, free_energy)

    def search_rhos(self, state: SearchState) -> List[np.ndarray]:
        """Return the local density matrices of a :class:`SearchState`."""
        return self._states_list(state.groups)

    def search_step(
        self,
        state: SearchState,
        alpha: float = 1.0,
        max_halvings: int = 10,
        armijo: float = 1e-4,
    ) -> Tuple[SearchState, float, float]:
        r"""Perform a damped self-consistent step of the mean field.

        The local states are :math:`\rho_i = e^{-K_i}/Z_i`, and the
        mean-field operators :math:`h_i` define the direction
        :math:`\delta K_i = h_i - K_i`. Along it, the free energy has the
        slope :math:`-\sum_i \mathrm{Tr}[\delta K_i R_i[\delta K_i]]`, which
        is negative (:math:`R_i` is positive definite), so the direction is
        a descent direction. The new generators are
        :math:`K_i + \alpha\,\delta K_i`. The step starts at
        :math:`\alpha_0` and is reduced, while the Armijo condition

        .. math::

            F(\alpha) \le F(0) + c\,\alpha\,F'(0)

        fails, to the minimizer of the parabola through :math:`F(0)`,
        :math:`F'(0)` and :math:`F(\alpha)` (kept between 0.1 and 0.5 times
        the failed step). Once the condition holds, the same parabola gives
        a refined step, which is evaluated (one more free energy) and used
        if it lowers the free energy further.

        ``alpha = 1`` is the full self-consistent step
        (:meth:`self_consistent_update`).

        Parameters
        ----------
        state : SearchState
            The state, from :meth:`search_state` or a previous step.
        alpha : float, optional
            The first step to try. The default is 1.
        max_halvings : int, optional
            Maximum number of reductions of the step. The default is 10.
        armijo : float, optional
            The constant :math:`c` of the condition. The default is 1e-4.

        Returns
        -------
        SearchState
            The new state. It is ``state`` itself if it is stationary.
        alpha : float
            The step that was accepted. If the condition is not satisfied
            by any step, the last one is used.
        slope : float
            The derivative of the free energy along the direction at the
            starting state. It is zero (to rounding) at a stationary
            point, and then the state is not changed.
        """
        groups = state.groups
        free_energy = state.free_energy
        fields = self._mean_fields(groups)
        slope = 0.0
        directions: Dict[int, np.ndarray] = {}
        for dim, local in groups.items():
            directions[dim] = (
                0.5 * (fields[dim] + fields[dim].conj().swapaxes(-1, -2))
                - local.generator
            )
            response = _kubo_mori_response(local, directions[dim][None])[0]
            slope -= float(np.einsum("nij,nji->", directions[dim], response).real)
        if slope > -QALMA_TOLERANCE * max(1.0, abs(free_energy)):
            return state, 1.0, 0.0

        def trial(step: float) -> Tuple[Dict[int, _LocalState], float]:
            """Local states and free energy at the step ``step``."""
            trial_groups = {
                dim: _gibbs_state(groups[dim].generator + step * directions[dim])
                for dim in groups
            }
            trial_energy = self._energy(trial_groups) + sum(
                local.neg_entropy for local in trial_groups.values()
            )
            return trial_groups, trial_energy

        def minimizer(step: float, energy: float) -> float:
            """Minimizer of the parabola through F(0), F'(0) and F(step)."""
            curvature = energy - free_energy - slope * step
            if curvature <= 0.0:
                return math.inf
            return -slope * step * step / (2.0 * curvature)

        new_groups, new_energy = groups, free_energy
        used = alpha
        accepted = False
        for _ in range(max_halvings + 1):
            new_groups, new_energy = trial(alpha)
            used = alpha
            if new_energy <= free_energy + armijo * alpha * slope:
                accepted = True
                break
            # Backtracking by quadratic interpolation, kept between 0.1 and
            # 0.5 times the failed step.
            alpha *= min(0.5, max(0.1, minimizer(alpha, new_energy) / alpha))
        if not accepted:
            return SearchState(new_groups, new_energy), used, slope
        # Refine the accepted step with the minimizer of the parabola.
        alpha = used
        refined = minimizer(alpha, new_energy)
        if 0.05 * alpha <= refined < 0.9 * alpha:
            refined_groups, refined_energy = trial(refined)
            if refined_energy < new_energy:
                return SearchState(refined_groups, refined_energy), refined, slope
        return SearchState(new_groups, new_energy), alpha, slope

    def self_consistent_search(
        self,
        rhos: Sequence[np.ndarray],
        generators: Optional[Sequence[np.ndarray]] = None,
        alpha: float = 1.0,
        max_halvings: int = 10,
        armijo: float = 1e-4,
    ) -> Tuple[List[np.ndarray], List[np.ndarray], float, float]:
        r"""Perform a damped self-consistent step of the mean field.

        It is :meth:`search_step` on arrays: see there for the algorithm.

        Parameters
        ----------
        rhos : sequence of numpy.ndarray
            The local density matrices :math:`\rho_i`.
        generators : sequence of numpy.ndarray, optional
            The matrices :math:`K_i` of the states. By default,
            :math:`-\ln\rho_i`.
        alpha : float, optional
            The first step to try. The default is 1.
        max_halvings : int, optional
            Maximum number of reductions of the step. The default is 10.
        armijo : float, optional
            The constant :math:`c` of the condition. The default is 1e-4.

        Returns
        -------
        rhos : list of numpy.ndarray
            The new local density matrices.
        generators : list of numpy.ndarray
            The new matrices :math:`K_i`.
        alpha : float
            The step that was accepted.
        slope : float
            The derivative of the free energy along the direction at the
            starting state.
        """
        new, used, slope = self.search_step(
            self.search_state(rhos, generators), alpha, max_halvings, armijo
        )
        return (
            self._states_list(new.groups),
            self._matrices_list({d: s.generator for d, s in new.groups.items()}),
            used,
            slope,
        )

    def gibbs_states(self, generators: Sequence[np.ndarray]) -> List[np.ndarray]:
        r"""Return the local states :math:`e^{-K_i}/Z_i` of local generators.

        Parameters
        ----------
        generators : sequence of numpy.ndarray
            The matrix :math:`K_i` of each site.

        Returns
        -------
        list of numpy.ndarray
            The local density matrices.
        """
        return self._states_list(self._groups_from_states(generators, gibbs=True))

    def quadratic_form(
        self, rhos: Sequence[np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        r"""Return the two-body projection of :math:`H` as a quadratic form.

        The projection :math:`\pi^{(2)}` of :math:`H` relative to
        :math:`\sigma = \otimes_i \rho_i` (the one used by
        :func:`~qalma.projections.n_body_projection`) is written in the
        orthonormal basis of traceless Hermitian matrices of each site,
        :math:`E_{i\mu}`, as

        .. math::

            \pi^{(2)}(H) = c + \sum_{i\mu} \ell_{i\mu} E_{i\mu}
            + 2\sum_{i<j} \sum_{\mu\nu} M_{i\mu,j\nu}
            E_{i\mu} E_{j\nu}.

        Parameters
        ----------
        rhos : sequence of numpy.ndarray
            The local density matrices of the reference state.

        Returns
        -------
        matrix : numpy.ndarray
            The real symmetric matrix :math:`M` (dense; see
            :meth:`quadratic_form_sparse` to avoid storing the zeros).
        linear : numpy.ndarray
            The coefficients :math:`\ell`.
        offsets : numpy.ndarray
            The first index of each site in ``matrix`` and ``linear``.
        """
        matrix, linear, offsets = self.quadratic_form_sparse(rhos)
        return matrix.toarray(), linear, offsets

    def quadratic_form_sparse(
        self, rhos: Sequence[np.ndarray]
    ) -> Tuple[_sparse.csr_matrix, np.ndarray, np.ndarray]:
        r"""Sparse version of :meth:`quadratic_form`.

        Returns the same quadratic form, with ``matrix`` as a
        :class:`scipy.sparse.csr_matrix`. The matrix is assembled from the
        non-zero entries of each block of :math:`H`, so that a sparse coupling
        (short range) never allocates the :math:`O(N^2)` dense array.
        """
        dims = self._dims
        bases = {d: _hs_basis(d) for d in set(dims)}
        offsets = np.concatenate([[0], np.cumsum([d * d - 1 for d in dims])])
        total = int(offsets[-1])
        row_chunks: List[np.ndarray] = []
        col_chunks: List[np.ndarray] = []
        val_chunks: List[np.ndarray] = []
        linear = np.zeros(total)
        avg = [
            np.einsum("ij,mji->m", np.asarray(rhos[i]), bases[dims[i]])[1:].real
            for i in range(self._n_sites)
        ]
        for block in self._block_groups:
            legs = len(block.dims)
            sites = [
                self._site_groups[block.dims[j]].sites[block.positions[j]]
                for j in range(legs)
            ]
            coeffs = _basis_coefficients(block.tensors, [bases[d] for d in block.dims])
            coeffs = _center_coefficients(
                coeffs,
                [np.array([avg[s] for s in sites[j]]) for j in range(legs)],
                block.dims,
            )
            norms = [1.0 / np.sqrt(d) for d in block.dims]

            def _entries(keep: Tuple[int, ...]) -> np.ndarray:
                index = (slice(None),) + tuple(
                    slice(1, None) if j in keep else 0 for j in range(legs)
                )
                value = coeffs[index]
                for j in range(legs):
                    if j not in keep:
                        value = value * norms[j]
                return value.real

            def _rows(leg: int) -> np.ndarray:
                width = block.dims[leg] ** 2 - 1
                return offsets[sites[leg]][:, None] + np.arange(width)[None, :]

            for leg in range(legs):
                np.add.at(linear, _rows(leg), _entries((leg,)))
            for leg_a in range(legs):
                for leg_b in range(leg_a + 1, legs):
                    value = 0.5 * _entries((leg_a, leg_b))
                    rows = np.broadcast_to(_rows(leg_a)[:, :, None], value.shape)
                    cols = np.broadcast_to(_rows(leg_b)[:, None, :], value.shape)
                    keep = value != 0.0
                    row_chunks += [rows[keep], cols[keep]]
                    col_chunks += [cols[keep], rows[keep]]
                    val_chunks += [value[keep], value[keep]]
        if val_chunks:
            matrix = _sparse.coo_matrix(
                (
                    np.concatenate(val_chunks),
                    (np.concatenate(row_chunks), np.concatenate(col_chunks)),
                ),
                shape=(total, total),
            ).tocsr()  # duplicated entries are added
        else:
            matrix = _sparse.csr_matrix((total, total))
        return matrix, linear, offsets

    def reference_generators(
        self, rhos: Sequence[np.ndarray], count: int
    ) -> Tuple[List[Dict[int, np.ndarray]], Dict[int, np.ndarray]]:
        r"""Return the generators of the variational family around ``rhos``.

        Diagonalize the quadratic form of :meth:`quadratic_form` and keep the
        ``count`` most negative eigenvalues :math:`w_a` (and the ones that are
        degenerate with the last one), for which the quadratic form of
        :math:`-H` is positive. The generators are
        :math:`G_a = \sqrt{-w_a}\, Q_a`, with :math:`Q_a` the eigenvectors,
        and the fixed term :math:`k_0` is the linear part.

        Parameters
        ----------
        rhos : sequence of numpy.ndarray
            The local density matrices of the reference state.
        count : int
            The number of generators. It is extended to include the modes
            with a weight degenerate with the last one (a multiplet is not
            split), see
            :func:`~qalma.operators.quadratic.build.count_with_degenerate`.

        Returns
        -------
        generators : list of dict
            One dict per mode, mapping the site index to the local matrix.
        linear : dict
            The matrices of the linear term, per site.
        """
        matrix, linear, offsets = self.quadratic_form_sparse(rhos)
        bases = {d: _hs_basis(d) for d in set(self._dims)}
        weights, vectors = _softest_modes(matrix, count)
        # The weights are negative and in ascending order: the most negative first.
        # The modes that are degenerate with the last one kept are also kept.
        num_modes = count_with_degenerate(list(weights), count)
        generators: List[Dict[int, np.ndarray]] = []
        for a in range(len(weights))[:num_modes]:
            gen: Dict[int, np.ndarray] = {}
            for site, dim in enumerate(self._dims):
                coef = vectors[offsets[site] : offsets[site + 1], a] * np.sqrt(
                    -weights[a]
                )
                if np.abs(coef).max() > 0:
                    gen[site] = np.einsum("m,mij->ij", coef, bases[dim][1:])
            generators.append(gen)
        k0 = {
            site: np.einsum(
                "m,mij->ij", linear[offsets[site] : offsets[site + 1]], bases[dim][1:]
            )
            for site, dim in enumerate(self._dims)
        }
        return generators, k0

    def with_generators(
        self,
        generators: Sequence[Dict[int, np.ndarray]],
        linear: Optional[Dict[int, np.ndarray]] = None,
    ) -> "ProductStateKernel":
        """Return a kernel of the same H with other generators.

        The terms of H are shared, so it is cheap.

        Parameters
        ----------
        generators : sequence of dict
            The new one-body generators.
        linear : dict, optional
            The new fixed one-body term.

        Returns
        -------
        ProductStateKernel
        """
        other = copy.copy(self)
        other.n_generators = len(generators)
        other._cache = None
        other._site_groups = {}
        other._where = {}
        other._build_site_groups(self._dims, generators, linear or {})
        return other
