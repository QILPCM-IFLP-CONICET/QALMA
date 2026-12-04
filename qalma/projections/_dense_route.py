r"""Array route of the n-body projection of dense terms.

The terms of an operator are extracted once as dense tensors, keyed by their
support (as :class:`~qalma.meanfield.product_kernel.ProductStateKernel`
does). The terms that act on more than :math:`n` sites are projected in
batches of terms with the same local dimensions, and the results are
accumulated by support as arrays. The operators of the result are built once,
at the end.

The projection of a tensor :math:`X` on the support :math:`S` (:math:`|S|=k`)
relative to the product state :math:`\otimes_i\sigma_i` is, by
inclusion-exclusion,

.. math::

    \pi^{(n)}X = \sum_{|U|\le n} c_{|U|}\,
    \mathrm{Tr}_{S\setminus U}[\sigma_{S\setminus U}X]\otimes 1,
    \qquad
    c_u = \sum_{t=u}^{n}\binom{k-u}{t-u}(-1)^{t-u}.

The reductions :math:`\mathrm{Tr}_{S\setminus U}` are computed depth-first,
removing the sites in increasing order and reusing the reduction of the
parent, so each one costs a single partial trace of a smaller tensor.
"""

import math
from typing import Callable, Dict, Iterable, List, Optional, Tuple, cast

import numpy as np
from qutip import Qobj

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
from qalma.operators.pauli import PauliStringOperator
from qalma.operators.quadratic import QuadraticFormOperator
from qalma.operators.states.product import ProductDensityOperator
from qalma.operators.tensor_product import TensorProductOperator

# Products with up to this number of factors are projected as dense tensors;
# longer products are expanded in their fluctuations (the dense tensor grows
# as d**(2k), the expansion as the number of terms of the result).
DENSE_PRODUCT_MAX_SITES = 7

# Tensors with at least this number of rows per state are contracted through
# BLAS.
_BLAS_MIN_ROWS = 1024

# Batches with more tensors than this merge their repeated supports with
# ``np.unique``; smaller ones, one by one.
_UNIQUE_MIN_BATCH = 32

# Maximum number of tensor entries reduced in one batch.
_BATCH_ENTRIES = 1 << 22

_PRODUCT_TYPES = (ProductOperator, PauliStringOperator, TensorProductOperator)

Key = Tuple[int, ...]


def _matrix(operator) -> np.ndarray:
    """Return a local operator as a dense array."""
    return np.asarray(
        operator.full() if hasattr(operator, "full") else operator, dtype=complex
    )


def _contract(tensor: np.ndarray, j: int, m: int, state: np.ndarray) -> np.ndarray:
    r"""Contract the leg ``j`` of a batch of tensors with a batch of states.

    ``tensor`` has shape ``(B, r_1..r_m, c_1..c_m)`` and ``state`` ``(B, d, d)``;
    the result is :math:`\sum_{rc}X_{..r..c..}\,\rho_{cr}`. Large tensors are
    contracted with a batched matrix product (through BLAS); small ones with
    ``einsum``, which avoids one BLAS call per tensor of the batch.
    """
    batch, dim = len(tensor), state.shape[-1]
    rest = tensor.size // (batch * dim * dim)
    if rest < _BLAS_MIN_ROWS:
        # Labels: 0 is the batch, 1..2m the legs of the tensor.
        labels = list(range(2 * m + 1))
        row, col = 1 + j, 1 + m + j
        out = [label for label in labels if label not in (row, col)]
        return np.einsum(tensor, labels, state, [0, col, row], out)
    moved = np.moveaxis(tensor, (1 + j, 1 + m + j), (-2, -1))
    vectors = np.transpose(state, (0, 2, 1)).reshape(batch, dim * dim, 1)
    result = np.matmul(moved.reshape(batch, rest, dim * dim), vectors)
    return result.reshape(moved.shape[:-2])


_SITE_TABLES: Dict[int, Tuple[object, Tuple[str, ...], Dict[str, int], List[int]]] = {}


def _site_table(system) -> Tuple[Tuple[str, ...], Dict[str, int], List[int]]:
    """Return the site names, their indices and dimensions, cached by system."""
    entry = _SITE_TABLES.get(id(system))
    if entry is None or entry[0] is not system:
        names = tuple(system.sites)
        entry = (
            system,
            names,
            {name: i for i, name in enumerate(names)},
            [system.dimensions[name] for name in names],
        )
        if len(_SITE_TABLES) >= 16:
            _SITE_TABLES.clear()
        _SITE_TABLES[id(system)] = entry
    return entry[1], entry[2], entry[3]


class DenseAccumulator:
    """Collect the terms of an operator as dense matrices, keyed by support.

    The keys are the indices of the sites in the system, in increasing order;
    the tensors of the terms are permuted to that order.
    """

    def __init__(
        self,
        system,
        n_max: int,
        sigma: Optional[ProductDensityOperator],
        hermitian: bool = False,
    ) -> None:
        self.system = system
        # The projection commutes with the adjoint, so the projection of a
        # Hermitian operator is Hermitian: the result is symmetrized, to
        # remove the rounding errors.
        self.hermitian = hermitian
        self.n_max = n_max
        self.sigma = sigma
        self.names, self.index, self.dims = _site_table(system)
        # Projected (or already short) terms, as matrices.
        self.matrices: Dict[Key, np.ndarray] = {}
        self.scalar: complex = 0.0
        # Terms to project, grouped by their dimensions.
        self.pending: Dict[Tuple[int, ...], List[Tuple[Key, np.ndarray]]] = {}
        # Terms kept as operators.
        self.operators: List[Operator] = []
        self._states: Dict[int, Optional[np.ndarray]] = {}

    # ------------------------------------------------------------- input

    def add_matrix(self, key: Key, matrix: np.ndarray) -> None:
        """Add a term that acts on at most ``n_max`` sites."""
        if not key:
            self.scalar += complex(matrix.reshape(-1)[0])
            return
        current = self.matrices.get(key)
        self.matrices[key] = matrix if current is None else current + matrix

    def add_tensor(self, names: Iterable[str], tensor: np.ndarray) -> None:
        """Add a term given as a tensor ``(r_1..r_k, c_1..c_k)`` on ``names``."""
        sites = [self.index[name] for name in names]
        k = len(sites)
        order = sorted(range(k), key=lambda j: sites[j])
        if order != list(range(k)):
            tensor = np.transpose(tensor, order + [k + j for j in order])
        key = tuple(sites[j] for j in order)
        dims = tuple(self.dims[s] for s in key)
        if k <= self.n_max:
            dim = int(np.prod(dims)) if dims else 1
            self.add_matrix(key, tensor.reshape(dim, dim))
            return
        self.pending.setdefault(dims, []).append((key, tensor))

    def add_term(self, term: Operator, fallback: Callable) -> None:
        """Add a term of a sum.

        Scalars, local operators, dense blocks and short products are added
        as arrays. Longer products and other operators are projected by
        ``fallback`` (if they act on more than ``n_max`` sites), and the terms
        of the result are added in turn.
        """
        kind = type(term)
        if kind is ScalarOperator:
            self.scalar += complex(term.prefactor)
        elif kind is LocalOperator:
            local = cast(LocalOperator, term)
            self.add_matrix(
                (self.index[local.site],),
                complex(local.prefactor) * _matrix(local.operator),
            )
        elif kind is BlockOperator:
            block = cast(BlockOperator, term)
            site_names = block.site_names
            names = sorted(site_names, key=lambda name: site_names[name])
            dims = [self.dims[self.index[name]] for name in names]
            tensor = complex(block.prefactor) * _matrix(block.operator)
            self.add_tensor(names, tensor.reshape(dims + dims))
        elif kind in _PRODUCT_TYPES and len(
            cast(ProductOperator, term).site_factors
        ) <= max(DENSE_PRODUCT_MAX_SITES, self.n_max):
            factors = cast(ProductOperator, term).site_factors
            names = list(factors)
            if not names:
                self.scalar += complex(term.prefactor)
                return
            if len(names) > DENSE_PRODUCT_MAX_SITES:
                # Short enough to be kept, too long to be dense.
                self.operators.append(term)
                return
            matrix = np.ones((1, 1), dtype=complex)
            for name in names:
                matrix = np.kron(matrix, _matrix(factors[name]))
            dims = [self.dims[self.index[name]] for name in names]
            self.add_tensor(
                names, (complex(term.prefactor) * matrix).reshape(dims + dims)
            )
        elif len(term.acts_over()) <= self.n_max:
            self.operators.append(term)
        else:
            projected = fallback(term)
            if isinstance(projected, QuadraticFormOperator):
                # A two-body quadratic form acts on many sites, but it is
                # already projected.
                self.operators.append(projected)
                return
            terms = getattr(projected, "terms", None)
            for sub_term in (projected,) if terms is None else projected.flat().terms:
                if len(sub_term.acts_over()) > self.n_max:
                    raise TypeError(
                        f"the projection of a {kind.__name__} has a term on more "
                        f"than {self.n_max} sites."
                    )
                self.add_term(sub_term, fallback)

    # --------------------------------------------------------- reduction

    def _state(self, site: int) -> Optional[np.ndarray]:
        """The state of ``site``, or ``None`` if it is maximally mixed."""
        if site not in self._states:
            state = None
            if self.sigma is not None:
                rho = np.asarray(self.sigma.site_factors[self.names[site]])
                dim = self.dims[site]
                if not np.array_equal(rho, np.eye(dim) / dim):
                    state = rho
            self._states[site] = state
        return self._states[site]

    def project_pending(self) -> None:
        """Project the pending terms and accumulate the results."""
        n_max = self.n_max
        for dims, items in self.pending.items():
            k = len(dims)
            coefficients = [
                sum(
                    float(math.comb(k - u, t - u)) * (-1) ** (t - u)
                    for t in range(u, n_max + 1)
                )
                for u in range(n_max + 1)
            ]
            # Merge the terms with the same support.
            merged: Dict[Key, np.ndarray] = {}
            for key, tensor in items:
                current = merged.get(key)
                merged[key] = tensor if current is None else current + tensor
            keys = list(merged)
            size = int(np.prod(dims)) ** 2
            batch = max(1, _BATCH_ENTRIES // size)
            for start in range(0, len(keys), batch):
                chunk = keys[start : start + batch]
                self._reduce(
                    np.array(chunk, dtype=int),
                    np.stack([merged[key] for key in chunk]),
                    dims,
                    coefficients,
                )
        self.pending = {}

    def _reduce(
        self,
        sites: np.ndarray,
        tensors: np.ndarray,
        dims: Tuple[int, ...],
        coefficients: List[float],
    ) -> None:
        """Reduce a batch of tensors ``(B, r_1..r_k, c_1..c_k)`` on ``sites``."""
        n_max = self.n_max
        legs_state: List[Optional[np.ndarray]] = []
        states: List[List[Optional[np.ndarray]]] = (
            [[None]] * len(dims)
            if self.sigma is None
            else [[self._state(int(s)) for s in sites[:, j]] for j in range(len(dims))]
        )
        for j, column in enumerate(states):
            if all(state is None for state in column):
                legs_state.append(None)
            else:
                dim = dims[j]
                legs_state.append(
                    np.stack(
                        [
                            np.eye(dim) / dim if state is None else state
                            for state in column
                        ]
                    )
                )

        def emit(tensor: np.ndarray, legs: List[int]) -> None:
            coefficient = coefficients[len(legs)]
            if coefficient == 0:
                return
            if not legs:
                self.scalar += coefficient * complex(tensor.sum())
                return
            dim = int(np.prod([dims[j] for j in legs]))
            matrices = coefficient * tensor.reshape(len(tensor), dim, dim)
            keys = sites[:, legs]
            if len(keys) <= _UNIQUE_MIN_BATCH:
                # ``add_matrix`` merges the repeated supports.
                for key, matrix in zip(keys.tolist(), matrices):
                    self.add_matrix(tuple(key), matrix)
                return
            unique, inverse = np.unique(keys, axis=0, return_inverse=True)
            if len(unique) < len(keys):
                # ``unique`` is sorted: sum the matrices in its order.
                summed = np.zeros((len(unique), dim, dim), dtype=complex)
                np.add.at(summed, inverse.reshape(-1), matrices)
                keys, matrices = unique, summed
            for key, matrix in zip(keys, matrices):
                self.add_matrix(tuple(int(s) for s in key), matrix)

        def descend(tensor: np.ndarray, legs: List[int], start: int) -> None:
            # The sites before ``start`` are never removed below this node, so
            # only the children with ``j <= n_max`` lead to reductions on at
            # most ``n_max`` sites.
            m = len(legs)
            if m <= n_max:
                emit(tensor, legs)
            for j in range(start, min(m, n_max + 1)):
                leg = legs[j]
                state = legs_state[leg]
                if state is None:
                    reduced = np.trace(tensor, axis1=1 + j, axis2=1 + m + j) / dims[leg]
                else:
                    reduced = _contract(tensor, j, m, state)
                descend(reduced, legs[:j] + legs[j + 1 :], j)

        descend(tensors, list(range(len(dims))), 0)

    # ------------------------------------------------------------ output

    def build(self) -> Operator:
        """Return the accumulated operator.

        Unless some terms were kept as operators, the result is built in the
        form of :meth:`SumOperator.simplify` (the blocks, by support, then the
        scalar and the one-body terms), and marked as simplified.
        """
        self.project_pending()
        system = self.system
        hermitian = self.hermitian
        isherm = True if hermitian else None
        locals_: List[Operator] = []
        blocks: List[Operator] = []
        for key in sorted(self.matrices):
            matrix = self.matrices[key]
            if hermitian:
                matrix = 0.5 * (matrix + matrix.conj().T)
            names = [self.names[s] for s in key]
            if len(key) == 1:
                locals_.append(LocalOperator(names[0], matrix, system))
                continue
            dims = [self.dims[s] for s in key]
            blocks.append(
                BlockOperator(
                    Qobj(matrix, dims=[dims, dims]),
                    system,
                    names={name: i for i, name in enumerate(names)},
                )
            )
        scalar = self.scalar.real if hermitian else self.scalar
        one_body: List[Operator] = []
        if scalar != 0:
            one_body.append(ScalarOperator(scalar, system))
        one_body.extend(locals_)

        if self.operators:
            terms = blocks + list(self.operators) + one_body
            return iterable_to_operator(terms, system)

        if len(one_body) > 1:
            one_body = [
                OneBodyOperator(
                    tuple(one_body),
                    system,
                    check_and_convert=False,
                    isherm=isherm,
                    simplified=True,
                )
            ]
        terms = blocks + one_body
        if not terms:
            return ScalarOperator(0, system)
        if len(terms) == 1:
            return terms[0]
        return SumOperator(tuple(terms), system, isherm=isherm, simplified=True)
