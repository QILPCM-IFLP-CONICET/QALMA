r"""Coupling data of operators with one and two-body terms.

Each two-site block :math:`h_{ij}` is projected directly on an orthonormal
basis of local operators,
:math:`M_{ij,\mu\nu}={\rm Tr}[h_{ij}\,e_\mu\otimes e_\nu]`, without
decomposing it first as a sum of products. The one-body part induced by the
reference product state :math:`\sigma` is given by the partial averages
:math:`{\rm Tr}_j[\sigma_j h_{ij}]`.
"""

from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import numpy as np
from qutip import Qobj
from scipy.sparse import csr_matrix, issparse

from qalma.operators.arithmetic import SumOperator
from qalma.operators.basic import Operator
from qalma.settings import QALMA_TOLERANCE

# Blocks larger than this are stored as sparse matrices.
_MAX_DENSE_BLOCK_SIZE = 16


class TwoBodyData(NamedTuple):
    """Dense decomposition of a sum of one and two-body terms.

    Attributes
    ----------
    constant : complex
        Sum of the scalar terms.
    local : dict[str, numpy.ndarray]
        One-site operators, including the partial averages of the pairs.
    pairs : dict[tuple[str, str], numpy.ndarray or scipy.sparse.csr_matrix]
        Two-site blocks, with the sites in lexicographical order. Large blocks
        are stored as sparse matrices, since there may be :math:`O(N^2)` of
        them.
    pair_means : complex
        Sum of the averages of the two-site blocks in the reference state.
    """

    constant: complex
    local: Dict[str, np.ndarray]
    pairs: Dict[Tuple[str, str], Any]
    pair_means: complex


def two_body_data(operator: Operator, sigma_ref) -> Optional[TwoBodyData]:
    r"""Collect the one and two-site dense blocks of ``operator``.

    Parameters
    ----------
    operator : Operator
        The operator.
    sigma_ref : ProductDensityOperator or None
        Reference product state. ``None`` stands for the maximally mixed one.

    Returns
    -------
    TwoBodyData or None
        ``None`` if some term acts on more than two sites.

    """
    operator = operator.flat()
    terms = operator.terms if isinstance(operator, SumOperator) else (operator,)
    by_support: Dict[tuple, List[Operator]] = {}
    constant: complex = 0.0
    # pylint: disable=import-outside-toplevel
    from qalma.operators.coupling import CouplingOperator

    blocks: Dict[tuple, np.ndarray] = {}
    for term in terms:
        if isinstance(term, CouplingOperator):
            for pair, matrix in term.pair_blocks():
                blocks[pair] = blocks[pair] + matrix if pair in blocks else matrix
            continue
        acts_over = term.acts_over()
        if acts_over is None or len(acts_over) > 2:
            return None
        if not acts_over:
            constant += getattr(term, "prefactor", 0.0)
            continue
        by_support.setdefault(tuple(sorted(acts_over)), []).append(term)

    dimensions = operator.system.dimensions
    rhos: Dict[str, np.ndarray] = {}

    def rho(site):
        if site not in rhos:
            rhos[site] = (
                np.eye(dimensions[site]) / dimensions[site]
                if sigma_ref is None
                else sigma_ref.site_factors_qutip[site].full()
            )
        return rhos[site]

    local: Dict[str, np.ndarray] = {}
    pairs: Dict[Tuple[str, str], Any] = {}
    pair_means: complex = 0.0

    def add_local(site, matrix):
        local[site] = local[site] + matrix if site in local else matrix

    for support in {**by_support, **blocks}:
        matrix = sum(
            term.to_qutip(support).full() for term in by_support.get(support, [])
        )
        matrix = matrix + blocks.get(support, 0)
        if len(support) == 1:
            add_local(support[0], matrix)
            continue
        site_i, site_j = support
        block = matrix.reshape((dimensions[site_i], dimensions[site_j]) * 2)
        reduced_i = np.einsum("abcd,db->ac", block, rho(site_j))
        add_local(site_i, reduced_i)
        add_local(site_j, np.einsum("abcd,ca->bd", block, rho(site_i)))
        pair_means += np.einsum("ab,ba->", rho(site_i), reduced_i)
        pairs[(site_i, site_j)] = (
            matrix if len(matrix) <= _MAX_DENSE_BLOCK_SIZE else csr_matrix(matrix)
        )
    return TwoBodyData(constant, local, pairs, pair_means)


def hermitian_traceless_basis(dim: int) -> np.ndarray:
    """Return an orthonormal basis of traceless Hermitian ``dim x dim`` matrices.

    The elements are the generalized Gell-Mann matrices, normalized with
    respect to the Hilbert-Schmidt product, in an array of shape
    ``(dim**2 - 1, dim, dim)``.
    """
    basis = []
    for j in range(dim):
        for k in range(j + 1, dim):
            symmetric = np.zeros((dim, dim), dtype=complex)
            symmetric[j, k] = symmetric[k, j] = np.sqrt(0.5)
            antisymmetric = np.zeros((dim, dim), dtype=complex)
            antisymmetric[j, k] = -1j * np.sqrt(0.5)
            antisymmetric[k, j] = 1j * np.sqrt(0.5)
            basis += [symmetric, antisymmetric]
    for level in range(1, dim):
        diagonal = np.zeros(dim)
        diagonal[:level] = 1.0
        diagonal[level] = -level
        basis.append(np.diag(diagonal / np.sqrt(level * (level + 1))).astype(complex))
    return np.array(basis).reshape((dim**2 - 1, dim, dim))


def coupling_matrix(
    data: TwoBodyData, dimensions: Dict[str, int]
) -> Tuple[Dict[str, List[Qobj]], np.ndarray]:
    r"""Local bases and coupling matrix of the two-site blocks.

    The basis of each site spans only the directions that appear in its
    couplings. If these are generated by some elements of the canonical
    basis, those elements are used, which keeps the matrix sparse.

    Parameters
    ----------
    data : TwoBodyData
        The blocks.
    dimensions : dict[str, int]
        Dimension of each site.

    Returns
    -------
    local_basis : dict[str, list[Qobj]]
        Orthonormal traceless Hermitian basis of each coupled site.
    matrix : numpy.ndarray
        Real symmetric coupling matrix, with the sites in lexicographical
        order.

    """
    canonical: Dict[int, np.ndarray] = {}
    coefficients = {}
    gram: Dict[str, np.ndarray] = {}
    for (site_i, site_j), block in data.pairs.items():
        dim_i, dim_j = dimensions[site_i], dimensions[site_j]
        for dim in (dim_i, dim_j):
            if dim not in canonical:
                basis = hermitian_traceless_basis(dim)
                # rows: Tr[h e] = sum_{ac} h_{ac} e_{ca}
                canonical[dim] = basis.transpose(0, 2, 1).reshape(len(basis), dim**2)
        realigned = (
            (block.toarray() if issparse(block) else block)
            .reshape(dim_i, dim_j, dim_i, dim_j)
            .transpose(0, 2, 1, 3)
            .reshape(dim_i**2, dim_j**2)
        )
        coeffs = np.real(canonical[dim_i] @ realigned @ canonical[dim_j].T)
        coeffs[np.abs(coeffs) < QALMA_TOLERANCE * 1e-3] = 0.0
        # keep only the rows and columns in use
        rows = np.flatnonzero(coeffs.any(axis=1))
        cols = np.flatnonzero(coeffs.any(axis=0))
        compact = coeffs[np.ix_(rows, cols)]
        coefficients[(site_i, site_j)] = (rows, cols, compact)
        for site, used, product in (
            (site_i, rows, compact @ compact.T),
            (site_j, cols, compact.T @ compact),
        ):
            if site not in gram:
                size = dimensions[site] ** 2 - 1
                gram[site] = np.zeros((size, size))
            gram[site][np.ix_(used, used)] += product

    local_basis: Dict[str, List[Qobj]] = {}
    rotations: Dict[str, np.ndarray] = {}
    for site in sorted(gram):
        product = gram[site]
        used = np.flatnonzero(np.diag(product) > 0)
        values, vectors = np.linalg.eigh(product[np.ix_(used, used)])
        keep = values > 1e-20 * max(values.max(initial=0.0), 1.0)
        rotation = np.zeros((len(product), int(keep.sum())))
        if keep.all():
            rotation[used, np.arange(len(used))] = 1.0
        else:
            rotation[used, :] = vectors[:, keep]
        if not rotation.shape[1]:
            continue
        rotations[site] = rotation
        dim = dimensions[site]
        elements = np.tensordot(rotation.T, hermitian_traceless_basis(dim), axes=1)
        qobjs = []
        for element in elements:
            qobj = Qobj(element, dims=[[dim], [dim]])
            qobj.isherm = True
            qobjs.append(qobj)
        local_basis[site] = qobjs

    positions: Dict[str, int] = {}
    size = 0
    for site, qobjs in local_basis.items():
        positions[site] = size
        size += len(qobjs)
    matrix = np.zeros((size, size))
    for (site_i, site_j), (rows, cols, compact) in coefficients.items():
        if site_i not in rotations or site_j not in rotations:
            continue
        entries = rotations[site_i][rows].T @ compact @ rotations[site_j][cols]
        first = slice(positions[site_i], positions[site_i] + entries.shape[0])
        second = slice(positions[site_j], positions[site_j] + entries.shape[1])
        matrix[first, second] = entries
        matrix[second, first] = entries.T
    return local_basis, matrix
