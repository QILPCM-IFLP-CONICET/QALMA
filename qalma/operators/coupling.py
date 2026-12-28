r"""Two-body interactions stored as a coupling matrix.

For systems with :math:`O(N^2)` coupled pairs, keeping an operator for each
pair takes a lot of memory. :class:`CouplingOperator` stores

.. math::

    H = \sum_{i<j}\sum_{\mu\nu} M_{i\mu,j\nu}\, e_{i\mu}\otimes e_{j\nu}
      = \frac{1}{2}\sum_{i\mu,j\nu} M_{i\mu,j\nu}\, e_{i\mu} e_{j\nu}

through the matrix :math:`M` and an orthonormal basis of traceless Hermitian
operators :math:`e_{i\mu}` on each site. Averages and variances in product
states, the mean field and the RPA work directly with :math:`M`. Any other
operation expands it as a sum of two-site operators.
"""

from typing import Dict, Iterator, List, Optional, Tuple, Union

import numpy as np
from qutip import Qobj
from scipy.sparse import block_diag, csr_matrix

from qalma.operators.arithmetic import SumOperator
from qalma.operators.basic import Operator
from qalma.operators.block import BlockOperator
from qalma.operators.product import ProductOperator, ScalarOperator
from qalma.operators.quadratic.two_body import hermitian_traceless_basis
from qalma.operators.simplify import _term_as_dense
from qalma.settings import QALMA_TOLERANCE

__all__ = ["CouplingBuilder", "CouplingOperator", "split_coupling"]


class CouplingOperator(Operator):
    """Sum of two-body interactions, stored as a coupling matrix.

    Parameters
    ----------
    local_basis : dict[str, numpy.ndarray]
        For each coupled site, an array ``(rank, dim, dim)`` with an
        orthonormal basis of traceless Hermitian operators.
    matrix : numpy.ndarray
        Real symmetric matrix of the couplings, with the sites in the order of
        ``local_basis`` and vanishing diagonal blocks.
    system : SystemDescriptor
        The system.

    """

    def __init__(self, local_basis, matrix, system):
        self.system = system
        self.local_basis = local_basis
        self.matrix = matrix
        self.positions: Dict[str, int] = {}
        size = 0
        for site, elements in local_basis.items():
            self.positions[site] = size
            size += len(elements)
        assert matrix.shape == (size, size)

    def __repr__(self) -> str:
        return (
            f"CouplingOperator over {len(self.local_basis)} sites, "
            f"{len(self.matrix)} local operators"
        )

    def __neg__(self):
        return self.scaled(-1.0)

    def scaled(self, value: float) -> "CouplingOperator":
        """Return ``value`` times the operator, for a real ``value``."""
        return CouplingOperator(self.local_basis, value * self.matrix, self.system)

    def acts_over(self) -> frozenset:
        return frozenset(self.local_basis)

    @property
    def isherm(self) -> bool:
        return True

    @property
    def is_zero(self) -> bool:
        return not np.any(self.matrix)

    @property
    def isdiagonal(self) -> bool:
        return all(
            np.allclose(e, np.diag(np.diagonal(e)))
            for elements in self.local_basis.values()
            for e in elements
        )

    def dag(self):
        return self

    def flat(self):
        return self

    def simplify(self):
        return self

    def tidyup(self, atol=None):
        return self

    def _slice(self, site: str) -> slice:
        start = self.positions[site]
        return slice(start, start + len(self.local_basis[site]))

    def pair_blocks(self) -> Iterator[Tuple[Tuple[str, str], np.ndarray]]:
        """Iterate over the coupled pairs and their two-site matrices."""
        sites = list(self.local_basis)
        flat = {
            site: elements.reshape(len(elements), elements.shape[1] ** 2)
            for site, elements in self.local_basis.items()
        }
        for i, first in enumerate(sites):
            rows = self.matrix[self._slice(first)]
            for second in sites[i + 1 :]:
                entries = rows[:, self._slice(second)]
                if not np.any(entries):
                    continue
                d_1 = self.local_basis[first].shape[1]
                d_2 = self.local_basis[second].shape[1]
                block = flat[first].T @ entries @ flat[second]
                block = block.reshape(d_1, d_1, d_2, d_2).transpose(0, 2, 1, 3)
                yield (first, second), block.reshape(d_1 * d_2, d_1 * d_2)

    def as_sum_of_products(self):
        """Expand as a sum of two-site operators."""
        dims = self.system.dimensions
        terms = tuple(
            BlockOperator(
                Qobj(matrix, dims=[[dims[a], dims[b]]] * 2),
                self.system,
                names={a: 0, b: 1},
            )
            for (a, b), matrix in self.pair_blocks()
        )
        if not terms:
            return ScalarOperator(0.0, self.system)
        if len(terms) == 1:
            return terms[0]
        return SumOperator(terms, self.system, True)

    def to_qutip(self, block: Optional[Tuple[str, ...]] = None):
        return self.as_sum_of_products().to_qutip(block)

    def partial_trace(self, sites):
        return self.as_sum_of_products().partial_trace(sites)

    def local_means(self, state) -> np.ndarray:
        """Averages of the local operators in a product state.

        ``None`` stands for the maximally mixed state.
        """
        means = np.zeros(len(self.matrix))
        if state is None:
            return means
        for site, elements in self.local_basis.items():
            rho = state.site_factors_qutip[site].full()
            means[self._slice(site)] = np.einsum("mab,ba->m", elements, rho).real
        return means

    def mean_field(self, means: np.ndarray) -> Dict[str, np.ndarray]:
        r"""One-site operators :math:`\sum_{j\mu\nu} M_{i\mu,j\nu} m_{j\nu} e_{i\mu}`."""
        field = self.matrix @ means
        return {
            site: np.tensordot(field[self._slice(site)], elements, axes=1)
            for site, elements in self.local_basis.items()
        }

    def expect_product(self, state) -> float:
        """Average in a product state."""
        means = self.local_means(state)
        return float(0.5 * means @ self.matrix @ means)

    def fluctuation_variance(self, state) -> float:
        r"""Variance of the two-body fluctuations in a product state.

        This is :math:`\sum_{i<j}\langle B_{ij}^2\rangle`, with
        :math:`B_{ij}` the part of each pair that averages to zero on both
        sites, equal to :math:`\frac12\sum (G M G^T)\circ M` with
        :math:`G` the block-diagonal covariance of the local operators.
        """
        blocks = []
        for site, elements in self.local_basis.items():
            rho = state.site_factors_qutip[site].full()
            means = np.einsum("mab,ba->m", elements, rho)
            delta = elements - means[:, None, None] * np.eye(len(rho))
            blocks.append(np.einsum("ab,mbc,nca->mn", rho, delta, delta, optimize=True))
        if not blocks:
            return 0.0
        covariance = csr_matrix(block_diag([csr_matrix(b) for b in blocks]))
        left = covariance @ self.matrix
        both = (covariance @ left.T).T
        return float(0.5 * np.real(np.sum(both * self.matrix)))


class CouplingBuilder:
    """Collect two-site matrices into a :class:`CouplingOperator`.

    Only the coefficients of each pair are kept, in an array for each pair of
    elements of the canonical local bases that appears in some coupling.
    """

    def __init__(self, system):
        self.system = system
        self.sites = sorted(system.sites)
        self.index = {site: pos for pos, site in enumerate(self.sites)}
        self.channels: Dict[Tuple[int, int], np.ndarray] = {}
        # non-Hermitian parts, which must cancel between the added matrices
        self.anti_channels: Dict[Tuple[int, int], np.ndarray] = {}
        self.local: Dict[str, np.ndarray] = {}
        self.constant: complex = 0.0
        self._canonical: Dict[int, np.ndarray] = {}

    def _rows(self, dim: int) -> np.ndarray:
        """Matrices whose product with ``h`` gives ``Tr[h e]``."""
        if dim not in self._canonical:
            basis = hermitian_traceless_basis(dim)
            self._canonical[dim] = basis.transpose(0, 2, 1).reshape(len(basis), dim**2)
        return self._canonical[dim]

    def _add_local(self, site, matrix):
        self.local[site] = self.local[site] + matrix if site in self.local else matrix

    def add(self, first: str, second: str, matrix: np.ndarray):
        """Add the two-site ``matrix`` acting on ``first, second``.

        The sum of the matrices added on each pair must be Hermitian.
        """
        dims = self.system.dimensions
        d_1, d_2 = dims[first], dims[second]
        block = matrix.reshape(d_1, d_2, d_1, d_2)
        mean = np.einsum("abab->", block) / (d_1 * d_2)
        self._add_local(first, np.einsum("abcb->ac", block) / d_2 - mean * np.eye(d_1))
        self._add_local(second, np.einsum("abad->bd", block) / d_1 - mean * np.eye(d_2))
        self.constant += mean
        realigned = block.transpose(0, 2, 1, 3).reshape(d_1**2, d_2**2)
        coeffs = self._rows(d_1) @ realigned @ self._rows(d_2).T
        i, j = self.index[first], self.index[second]
        for part, channels in (
            (coeffs.real, self.channels),
            (coeffs.imag, self.anti_channels),
        ):
            for mu, nu in zip(*np.nonzero(np.abs(part) > QALMA_TOLERANCE * 1e-3)):
                for key, row, col in (((mu, nu), i, j), ((nu, mu), j, i)):
                    if key not in channels:
                        channels[key] = np.zeros((len(self.sites), len(self.sites)))
                    channels[key][row, col] += part[mu, nu]

    def build(self) -> Optional[CouplingOperator]:
        """Return the operator, or ``None`` if there are no couplings.

        The one-body and scalar parts of the added matrices are left in
        ``local`` and ``constant``.

        Raises
        ------
        ValueError
            If the added couplings are not Hermitian.
        """
        for couplings in self.anti_channels.values():
            if np.abs(couplings).max() > QALMA_TOLERANCE:
                raise ValueError("The couplings are not Hermitian.")
        if not self.channels:
            return None
        dims = self.system.dimensions
        size = len(self.sites)
        used = sorted({mu for mu, _ in self.channels})
        slot = {mu: pos for pos, mu in enumerate(used)}
        full = np.zeros((size, len(used), size, len(used)))
        for (mu, nu), couplings in self.channels.items():
            full[:, slot[mu], :, slot[nu]] = couplings
        couplings_matrix = full.reshape(size * len(used), size * len(used))

        # On each site, keep only the directions that appear in its couplings
        rotations: List[np.ndarray] = []
        local_basis: Dict[str, np.ndarray] = {}
        for i, site in enumerate(self.sites):
            rows = couplings_matrix[i * len(used) : (i + 1) * len(used)]
            gram = rows @ rows.T
            active = np.flatnonzero(np.diag(gram) > 0)
            values, vectors = np.linalg.eigh(gram[np.ix_(active, active)])
            keep = values > 1e-20 * max(values.max(initial=0.0), 1.0)
            rotation = np.zeros((len(used), int(keep.sum())))
            if keep.all():
                rotation[active, np.arange(len(active))] = 1.0
            else:
                rotation[active, :] = vectors[:, keep]
            rotations.append(rotation)
            if not rotation.shape[1]:
                continue
            canonical = hermitian_traceless_basis(dims[site])
            elements = np.zeros((len(used), dims[site], dims[site]), dtype=complex)
            for mu, pos in slot.items():
                if mu < len(canonical):
                    elements[pos] = canonical[mu]
            local_basis[site] = np.tensordot(rotation.T, elements, axes=1)

        rotation = csr_matrix(block_diag([csr_matrix(r) for r in rotations]))
        matrix = rotation.T @ (rotation.T @ couplings_matrix.T).T
        return CouplingOperator(local_basis, np.asarray(matrix), self.system)


def dense_block(term: Operator, block: Tuple[str, str], dims) -> np.ndarray:
    """Dense matrix of a two-site term over ``block``."""
    if isinstance(term, SumOperator):
        size = dims[block[0]] * dims[block[1]]
        total = np.zeros((size, size), dtype=complex)
        for summand in term.terms:
            total += dense_block(summand, block, dims)
        return term.prefactor * total
    if type(term) is ProductOperator:
        # much faster than building a Qobj for each product
        return _term_as_dense(term, block, dims)
    return term.to_qutip(block).full()


def split_coupling(
    operator: Operator,
) -> Optional[Tuple[CouplingOperator, List[Operator]]]:
    """Split ``operator`` into one coupling operator and one-body terms.

    Return ``None`` if it does not have that form.
    """
    terms: Union[tuple, list] = (operator,)
    if isinstance(operator, SumOperator):
        terms = operator.flat().terms
    coupling = None
    rest: List[Operator] = []
    for term in terms:
        if isinstance(term, CouplingOperator):
            if coupling is not None:
                return None
            coupling = term
            continue
        acts_over = term.acts_over()
        if acts_over is None or len(acts_over) > 1:
            return None
        rest.append(term)
    return None if coupling is None else (coupling, rest)
