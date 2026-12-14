r"""Matrix-product operators built from sums of few-body terms.

The Hamiltonians of QALMA are sums of terms, each acting on a small set of
sites. Given the position of every site along the chain, each term is split
into local factors, and all of them are assembled in a finite-state-machine MPO.

The terms on two sites are compressed together. Written on a basis
:math:`e_{i\mu}` of traceless operators of each site,

.. math::

    \sum_{i<j} \sum_{\mu\nu} M_{i\mu,j\nu} e_{i\mu} e_{j\nu},

the number of channels that they need on a bond is the rank of the block of
:math:`M` with the sites on the left of the bond as rows and those on its right
as columns :cite:p:`Pirvu2010`. A singular value decomposition of these blocks,
built site by site, gives the channels. The one-body parts of the terms are
added to the local terms.

Products of local operators on three or more sites, like the Jordan-Wigner
strings of the fermions, are compressed in the same way, taking as columns the
different operators that the terms have on the right of the bond: terms that
end alike, or start alike, share their channels.

The other terms on three or more sites, given as dense matrices, are split by
successive SVDs (an *operator-Schmidt decomposition*) into a chain of local
factors, and each one adds its own channels to the bonds that it spans.

For two-body interactions between all the pairs of sites it grows at most
linearly with the length of the chain, and it stays bounded when the couplings
are uniform or decay as an exponential.

Convention: ``W[p]`` has indices ``(left, right, row, column)``, with
``<s| O |t> = W[..., s, t]``. The first tensor has ``left = 1`` and the last
one ``right = 1``.
"""

from typing import Dict, List, Sequence, Tuple

import numpy as np

__all__ = ["build_mpo", "mpo_to_dense", "term_to_factors"]

_START = "S"
_END = "E"


def term_to_factors(
    matrix: np.ndarray, dims: Sequence[int], tol: float = 1e-12
) -> List[np.ndarray]:
    """Operator-Schmidt decomposition of a ``k``-site operator.

    Parameters
    ----------
    matrix : ndarray
        Dense matrix of shape ``(D, D)``, ``D = prod(dims)``, in the tensor
        product order of ``dims``.
    dims : sequence of int
        Local dimensions of the ``k`` sites.
    tol : float, optional
        Relative threshold of the singular values kept at every cut.

    Returns
    -------
    list of ndarray
        ``k`` tensors ``B[j]`` of shape ``(r_{j-1}, d_j, d_j, r_j)`` with
        ``r_{-1} = r_{k-1} = 1`` such that the operator is the sum over the
        internal indices of the product of the ``B[j]``.
    """
    dims = [int(d) for d in dims]
    k = len(dims)
    tensor = np.asarray(matrix, dtype=complex).reshape(tuple(dims) * 2)
    order = [axis for j in range(k) for axis in (j, k + j)]
    rest = tensor.transpose(order).reshape(1, -1)
    factors: List[np.ndarray] = []
    r_prev = 1
    for dim in dims[:-1]:
        mat = rest.reshape(r_prev * dim * dim, -1)
        u_mat, s_vals, vh_mat = np.linalg.svd(mat, full_matrices=False)
        keep = max(1, int(np.sum(s_vals > tol * s_vals[0])))
        factors.append(u_mat[:, :keep].reshape(r_prev, dim, dim, keep))
        rest = s_vals[:keep, None] * vh_mat[:keep]
        r_prev = keep
    factors.append(rest.reshape(r_prev, dims[-1], dims[-1], 1))
    return factors


class _TwoBodyTerms:
    """Couplings between pairs of sites, on bases of traceless operators.

    The basis of each site spans only the operators that appear in the terms.
    It is orthonormal for the Hilbert-Schmidt product.
    """

    def __init__(self, dims: Sequence[int]):
        self.dims = dims
        self.basis = [np.zeros((0, d * d), dtype=complex) for d in dims]
        # couplings[i][j], i < j, has shape (size of basis i, size of basis j),
        # or smaller if the bases grew after it was last updated
        self.couplings: List[Dict[int, np.ndarray]] = [{} for _ in dims]
        self.local = [np.zeros((d, d), dtype=complex) for d in dims]
        self.scale = 0.0

    def _coefficients(self, site: int, vector: np.ndarray) -> np.ndarray:
        """Coefficients of ``vector`` on the basis of ``site``, extending it."""
        norm = np.linalg.norm(vector)
        if norm == 0:
            return np.zeros(0, dtype=complex)
        residual = vector / norm
        basis = self.basis[site]
        coeffs = basis.conj() @ residual
        residual = residual - coeffs @ basis
        # orthogonalize twice, to keep the basis orthonormal to machine precision
        correction = basis.conj() @ residual
        residual = residual - correction @ basis
        coeffs = coeffs + correction
        size = np.linalg.norm(residual)
        if size > 1e-12:
            self.basis[site] = np.vstack([basis, residual / size])
            coeffs = np.append(coeffs, size)
        return norm * coeffs

    def _couple(self, i: int, j: int, left: np.ndarray, right: np.ndarray) -> None:
        """Add the product ``left (x) right`` of traceless operators."""
        c_i = self._coefficients(i, left.reshape(-1))
        c_j = self._coefficients(j, right.reshape(-1))
        if not c_i.size or not c_j.size:
            return
        block = np.outer(c_i, c_j)
        self.scale = max(self.scale, float(np.abs(block).max()))
        old = self.couplings[i].get(j)
        if old is not None:
            block[: old.shape[0], : old.shape[1]] += old
        self.couplings[i][j] = block

    def add_product(self, i: int, j: int, op_i: np.ndarray, op_j: np.ndarray):
        """Add the term ``op_i (x) op_j``."""
        d_i, d_j = self.dims[i], self.dims[j]
        mean_i, mean_j = np.trace(op_i) / d_i, np.trace(op_j) / d_j
        traceless_i = op_i - mean_i * np.eye(d_i)
        traceless_j = op_j - mean_j * np.eye(d_j)
        self.local[i] += mean_j * traceless_i
        self.local[j] += mean_i * traceless_j
        # the constant goes to the first site of the chain
        self.local[0] += mean_i * mean_j * np.eye(self.dims[0])
        self._couple(i, j, traceless_i, traceless_j)

    def add_matrix(self, i: int, j: int, matrix: np.ndarray):
        """Add a term given as a dense matrix over the sites ``i`` and ``j``."""
        d_i, d_j = self.dims[i], self.dims[j]
        block = matrix.reshape(d_i, d_j, d_i, d_j)
        mean = np.einsum("abab->", block) / (d_i * d_j)
        part_i = np.einsum("abcb->ac", block) / d_j - mean * np.eye(d_i)
        part_j = np.einsum("abad->bd", block) / d_i - mean * np.eye(d_j)
        self.local[i] += part_i
        self.local[j] += part_j
        self.local[0] += mean * np.eye(self.dims[0])
        rest = block.transpose(0, 2, 1, 3).reshape(d_i**2, d_j**2)
        rest = (
            rest
            - mean * np.outer(np.eye(d_i), np.eye(d_j))
            - np.outer(part_i, np.eye(d_j))
            - np.outer(np.eye(d_i), part_j)
        )
        u_mat, s_vals, vh_mat = np.linalg.svd(rest, full_matrices=False)
        threshold = 1e-14 * np.linalg.norm(matrix)
        for k in np.flatnonzero(s_vals > threshold):
            self._couple(
                i,
                j,
                (s_vals[k] * u_mat[:, k]).reshape(d_i, d_i),
                vh_mat[k].reshape(d_j, d_j),
            )

    def channels(
        self, tol: float
    ) -> Tuple[List[int], List[Tuple[np.ndarray, np.ndarray, np.ndarray]]]:
        r"""Compress the couplings.

        Returns
        -------
        ranks : list of int
            Number of channels on every bond, ``ranks[b]`` for the bond
            between the sites ``b-1`` and ``b``.
        blocks : list of (opening, passing, closing)
            For each site, the coefficients that open a channel
            (``(size of basis, rank on the right)``), that carry one through
            the site (``(rank on the left, rank on the right)``) and that
            close one (``(rank on the left, size of basis)``).
        """
        sizes = [len(basis) for basis in self.basis]
        offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
        ranks = [0]
        blocks = []
        # The couplings across the bond are C R, where the rows of R are
        # orthonormal and the columns of C have norms s.
        right = np.zeros((0, offsets[-1]), dtype=complex)
        weights = np.zeros(0)
        for site, size in enumerate(sizes):
            start = offsets[site + 1]
            row = np.zeros((size, offsets[-1] - start), dtype=complex)
            for other, block in self.couplings[site].items():
                first = offsets[other] - start
                row[: block.shape[0], first : first + block.shape[1]] = block
            closing, ahead = right[:, :size], right[:, size:]
            stacked = np.vstack([weights[:, None] * ahead, row])
            u_mat, s_vals, vh_mat = np.linalg.svd(stacked, full_matrices=False)
            rank = 0
            if s_vals.size:
                threshold = max(tol * s_vals[0], 1e-15 * self.scale)
                rank = int(np.sum(s_vals > threshold))
            opening = u_mat[len(weights) :, :rank] * s_vals[:rank]
            right, weights = vh_mat[:rank], s_vals[:rank]
            blocks.append((opening, ahead @ right.conj().T, closing))
            ranks.append(rank)
        return ranks, blocks


class _ProductStrings:
    """Terms on three or more sites that are products of local operators.

    Every term is a word: a local operator, taken from a list for each site,
    on the sites from the first to the last one where it is not the identity.
    Words that coincide up to the identities are added up.
    """

    def __init__(self, two_body: _TwoBodyTerms):
        self.dims = two_body.dims
        self.two_body = two_body
        self.operators = [[np.eye(d, dtype=complex)] for d in self.dims]
        self.words: Dict[Tuple[int, Tuple[int, ...]], complex] = {}

    def _label(self, site: int, matrix: np.ndarray) -> Tuple[int, complex]:
        """Index of ``matrix`` in the operators of ``site``, and its factor."""
        absolute = np.abs(matrix)
        factor = matrix.flat[np.argmax(absolute >= (1 - 1e-8) * absolute.max())]
        matrix = matrix / factor
        for label, operator in enumerate(self.operators[site]):
            if np.allclose(operator, matrix, rtol=0, atol=1e-13):
                return label, factor
        self.operators[site].append(matrix)
        return len(self.operators[site]) - 1, factor

    def add(self, positions: Sequence[int], local_ops: Sequence[np.ndarray]):
        """Add the product of ``local_ops``, which acts on ``positions``."""
        coefficient: complex = 1.0
        word = {}
        for position, matrix in zip(positions, local_ops):
            label, factor = self._label(position, matrix)
            coefficient *= factor
            if label:
                word[position] = label
        operators = [self.operators[p][label] for p, label in word.items()]
        if not word:
            self.two_body.local[0] += coefficient * np.eye(self.dims[0])
        elif len(word) == 1:
            (position,) = word
            self.two_body.local[position] += coefficient * operators[0]
        elif len(word) == 2:
            first, second = word
            self.two_body.add_product(
                first, second, coefficient * operators[0], operators[1]
            )
        else:
            first, last = min(word), max(word)
            key = (first, tuple(word.get(p, 0) for p in range(first, last + 1)))
            self.words[key] = self.words.get(key, 0.0) + coefficient

    def channels(
        self, tol: float
    ) -> Tuple[List[int], List[Tuple[np.ndarray, np.ndarray, np.ndarray]]]:
        """Compress the words.

        Returns
        -------
        ranks : list of int
            Number of channels on every bond.
        blocks : list of (opening, passing, closing)
            For each site, the coefficients of its operators that open a
            channel (``(operators, rank on the right)``), that carry one
            through the site (``(rank on the left, operators, rank on the
            right)``) and that close one (``(rank on the left, operators)``).
        """
        n_sites = len(self.dims)
        # A suffix is what a word still has to apply from a site on. Equal
        # suffixes get the same number: suffixes[number] = (operator, rest),
        # where rest is the number of the suffix from the next site, or -1.
        numbers: Dict[Tuple[int, int], int] = {}
        suffixes: List[Tuple[int, int]] = []
        starting: List[list] = [[] for _ in range(n_sites)]
        scale = 0.0
        for (first, word), coefficient in self.words.items():
            rest = -1
            for label in reversed(word[1:]):
                key = (label, rest)
                rest = numbers.setdefault(key, len(suffixes))
                if rest == len(suffixes):
                    suffixes.append(key)
            starting[first].append((word[0], rest, coefficient))
            scale = max(scale, abs(coefficient))

        ranks = [0]
        blocks = []
        # The channels of a bond are combinations of the suffixes that are
        # pending there, with orthonormal rows ``right`` and norms ``weights``.
        right = np.zeros((0, 0), dtype=complex)
        weights = np.zeros(0)
        pending: List[int] = []
        for site, operators in enumerate(self.operators):
            rank_left, n_ops = len(weights), len(operators)
            columns: Dict[int, int] = {}
            carried, ending = [], []
            for index, number in enumerate(pending):
                label, rest = suffixes[number]
                if rest < 0:
                    ending.append((index, label))
                else:
                    column = columns.setdefault(rest, len(columns))
                    carried.append((index, label, column))
            started = [
                (label, columns.setdefault(rest, len(columns)), coefficient)
                for label, rest, coefficient in starting[site]
            ]
            ahead = np.zeros((rank_left, n_ops, len(columns)), dtype=complex)
            for index, label, column in carried:
                ahead[:, label, column] += right[:, index]
            closing = np.zeros((rank_left, n_ops), dtype=complex)
            for index, label in ending:
                closing[:, label] += right[:, index]
            stacked = np.zeros(((rank_left + 1) * n_ops, len(columns)), dtype=complex)
            stacked[: rank_left * n_ops] = (weights[:, None, None] * ahead).reshape(
                rank_left * n_ops, len(columns)
            )
            for label, column, coefficient in started:
                stacked[rank_left * n_ops + label, column] += coefficient

            u_mat, s_vals, vh_mat = np.linalg.svd(stacked, full_matrices=False)
            rank = 0
            if s_vals.size:
                rank = int(np.sum(s_vals > max(tol * s_vals[0], 1e-15 * scale)))
            opening = u_mat[rank_left * n_ops :, :rank] * s_vals[:rank]
            right, weights = vh_mat[:rank], s_vals[:rank]
            passing = ahead @ right.conj().T
            blocks.append((opening, passing, closing))
            ranks.append(rank)
            pending = list(columns)
        return ranks, blocks


def build_mpo(
    terms: Sequence[Tuple[Sequence[int], np.ndarray]],
    dims: Sequence[int],
    zero_tol: float = 1e-14,
    tol: float = 1e-12,
) -> List[np.ndarray]:
    """Assemble the MPO of a sum of few-body terms.

    Parameters
    ----------
    terms : sequence of (positions, matrix) or (positions, factors)
        Every term is given by the **ascending** positions along the chain
        where it acts and either its dense matrix, written in the
        tensor-product order of those positions, or, if the term is a product
        of local operators, the list of those operators (one matrix of shape
        ``(d, d)`` per position). The second form never builds a dense
        matrix, so the terms can cover as many sites as needed, as the ones
        that come from the Jordan-Wigner transformation of fermions.
    dims : sequence of int
        Local dimension at every position.
    zero_tol : float, optional
        Terms whose matrix has all its entries below this value are skipped.
    tol : float, optional
        Relative threshold of the singular values kept on every bond, for the
        couplings and products. The default keeps the operator exact up to rounding
        errors; larger values give an approximate MPO with a smaller bond
        dimension.

    Returns
    -------
    list of ndarray
        The MPO tensors ``W[p]`` of shape ``(D_p, D_{p+1}, d_p, d_p)``.
    """
    dims = [int(d) for d in dims]
    n_sites = len(dims)

    # Collect the two-body terms, and decompose the others.
    two_body = _TwoBodyTerms(dims)
    strings = _ProductStrings(two_body)
    decomposed = []
    # channels[b]: keys of the channels present in bond b (between b-1 and b)
    channels: List[List[object]] = [[] for _ in range(n_sites + 1)]
    channels[0] = [_START]
    channels[n_sites] = [_END]
    for bond in range(1, n_sites):
        channels[bond] = [_START, _END]
    long_channels: List[List[object]] = [[] for _ in range(n_sites + 1)]

    for t_idx, (positions, matrix) in enumerate(terms):
        positions = tuple(int(p) for p in positions)
        if list(positions) != sorted(set(positions)):
            raise ValueError("term positions must be strictly ascending")
        if isinstance(matrix, (list, tuple)):
            local_ops = [np.asarray(op, dtype=complex) for op in matrix]
            if len(local_ops) != len(positions):
                raise ValueError("a factor is needed for every position")
            for pos, op_mat in zip(positions, local_ops):
                if op_mat.shape != (dims[pos], dims[pos]):
                    raise ValueError(f"the factor at position {pos} has a wrong shape")
            if any(np.max(np.abs(op), initial=0.0) < zero_tol for op in local_ops):
                continue
            if len(positions) == 2:
                two_body.add_product(*positions, *local_ops)
                continue
            if len(positions) > 2:
                strings.add(positions, local_ops)
                continue
            factors = [op.reshape(1, *op.shape, 1) for op in local_ops]
        else:
            matrix = np.asarray(matrix, dtype=complex)
            if np.max(np.abs(matrix), initial=0.0) < zero_tol:
                continue
            if len(positions) == 2:
                two_body.add_matrix(*positions, matrix)
                continue
            factors = term_to_factors(matrix, [dims[p] for p in positions])
        decomposed.append((t_idx, positions, factors))
        for j in range(len(positions) - 1):
            rank = factors[j].shape[3]
            for bond in range(positions[j] + 1, positions[j + 1] + 1):
                long_channels[bond].extend((t_idx, j, alpha) for alpha in range(rank))

    # the words go first: the short ones are added to the two-body terms
    word_ranks, word_blocks = strings.channels(tol)
    ranks, blocks = two_body.channels(tol)
    for bond in range(1, n_sites):
        channels[bond].extend(("2", a) for a in range(ranks[bond]))
        channels[bond].extend(("w", a) for a in range(word_ranks[bond]))
        channels[bond].extend(long_channels[bond])

    index: List[Dict[object, int]] = [
        {key: i for i, key in enumerate(keys)} for keys in channels
    ]
    mpo = [
        np.zeros(
            (len(channels[p]), len(channels[p + 1]), dims[p], dims[p]), dtype=complex
        )
        for p in range(n_sites)
    ]

    # Identity channels
    for pos in range(n_sites):
        ident = np.eye(dims[pos])
        for key in (_START, _END):
            if key in index[pos] and key in index[pos + 1]:
                mpo[pos][index[pos][key], index[pos + 1][key]] = ident

    # Two-body terms. Their channels are contiguous, after START and END.
    for pos, (opening, passing, closing) in enumerate(blocks):
        elements = two_body.basis[pos].reshape(-1, dims[pos], dims[pos])
        if _START in index[pos]:
            start = index[pos][_START]
            if _END in index[pos + 1]:
                mpo[pos][start, index[pos + 1][_END]] += two_body.local[pos]
            if ranks[pos + 1]:
                first = index[pos + 1][("2", 0)]
                mpo[pos][start, first : first + ranks[pos + 1]] = np.tensordot(
                    opening.T, elements, axes=1
                )
        if ranks[pos]:
            first = index[pos][("2", 0)]
            rows = slice(first, first + ranks[pos])
            mpo[pos][rows, index[pos + 1][_END]] = np.tensordot(
                closing, elements, axes=1
            )
            if ranks[pos + 1]:
                nxt = index[pos + 1][("2", 0)]
                mpo[pos][rows, nxt : nxt + ranks[pos + 1]] = passing[
                    :, :, None, None
                ] * np.eye(dims[pos])

    # Products on three or more sites, with contiguous channels too.
    for pos, (opening, passing, closing) in enumerate(word_blocks):
        elements = np.array(strings.operators[pos])
        rank_left, rank_right = word_ranks[pos], word_ranks[pos + 1]
        nxt = index[pos + 1][("w", 0)] if rank_right else 0
        if rank_right and _START in index[pos]:
            mpo[pos][index[pos][_START], nxt : nxt + rank_right] = np.tensordot(
                opening.T, elements, axes=1
            )
        if rank_left:
            first = index[pos][("w", 0)]
            rows = slice(first, first + rank_left)
            mpo[pos][rows, index[pos + 1][_END]] += np.tensordot(
                closing, elements, axes=1
            )
            if rank_right:
                mpo[pos][rows, nxt : nxt + rank_right] = np.einsum(
                    "aob,oij->abij", passing, elements
                )

    # Longer terms given as dense matrices
    for t_idx, positions, factors in decomposed:
        k = len(positions)
        if k == 1:
            pos = positions[0]
            mpo[pos][index[pos][_START], index[pos + 1][_END]] += factors[0][0, :, :, 0]
            continue
        for j, pos in enumerate(positions):
            fac = factors[j]
            for alpha in range(fac.shape[0]):
                left_key = _START if j == 0 else (t_idx, j - 1, alpha)
                if j == 0 and alpha > 0:
                    break
                for beta in range(fac.shape[3]):
                    right_key = _END if j == k - 1 else (t_idx, j, beta)
                    mpo[pos][index[pos][left_key], index[pos + 1][right_key]] += fac[
                        alpha, :, :, beta
                    ]
            # Identity along the channels that jump over the sites in between
            if j < k - 1:
                for mid in range(pos + 1, positions[j + 1]):
                    ident = np.eye(dims[mid])
                    for alpha in range(fac.shape[3]):
                        chan = (t_idx, j, alpha)
                        mpo[mid][index[mid][chan], index[mid + 1][chan]] += ident
    return mpo


def mpo_to_dense(mpo: Sequence[np.ndarray]) -> np.ndarray:
    """Contract an MPO into a dense matrix. Exponential in the length."""
    result = mpo[0][0]  # (D_right, row, col)
    for tensor in mpo[1:]:
        result = np.einsum("aIJ,abst->bIsJt", result, tensor, optimize=True)
        shape = result.shape
        result = result.reshape(shape[0], shape[1] * shape[2], shape[3] * shape[4])
    return result[0]
