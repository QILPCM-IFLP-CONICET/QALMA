"""Functions for basic interface with qutip objects."""

import logging
from functools import lru_cache, reduce
from numbers import Real
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

# type: ignore[import-untyped]
from numpy import zeros as _np_zeros
from numpy.linalg import eigh as _eigh
from packaging.version import parse as parse_version
from qutip import (  # type: ignore[import-untyped]
    Qobj as _Qobj,
    __version__ as qutip_version_string,
    tensor as _qutip_tensor,
)
from qutip.core import data as _qutip_data
from qutip.core.data.csr import CSR as _Qutip_CSR, fast_from_scipy as _fast_from_scipy
from qutip.core.data.dense import (
    Dense as _Qutip_Dense,
    fast_from_numpy as _fast_from_numpy,
)
from scipy.linalg import logm as _scipy_logm, norm as _scipy_norm, svd as _svd
from scipy.sparse import csr_matrix as _sp_csr_matrix
from scipy.sparse.linalg import (
    ArpackError as _ArpackError,
    ArpackNoConvergence as _ArpackNoConvergence,
)

try:
    from qutip.core.dimensions import Dimensions as _Dimensions
except ImportError:  # pragma: no cover
    _Dimensions = None  # type: ignore[assignment,misc]

logger = logging.getLogger(__name__)

qutip_version = parse_version(qutip_version_string)


__all__ = [
    "extend_and_permute",
    "get_proper_spaces",
    "data_element_iterator",
    "is_empty_op",
    "decompose_qutip_operator_hermitian",
    "fast_logm",
]


@lru_cache(maxsize=4096)
def _square_dimensions(dims: Tuple[int, ...]):
    """The ``Dimensions`` of an operator over the subsystems ``dims``.

    Building the dimensions of a ``Qobj`` from lists is the most expensive part
    of ``qutip.tensor`` and ``Qobj.permute`` for the small operators of the
    blocks (16 us of 20 us); a ``Dimensions`` object is accepted as is.
    """
    return _Dimensions([list(dims), list(dims)])


def extend_and_permute(
    operator: _Qobj,
    prefactor=1,
    identities: Sequence[_Qobj] = (),
    shuffle: Optional[Sequence[int]] = None,
) -> _Qobj:
    """Compute ``(operator * prefactor)`` extended with ``identities`` and permuted.

    This is the same as::

        result = operator * prefactor
        if identities:
            result = qutip.tensor(result, *identities)
        if shuffle is not None:
            result = result.permute(shuffle)

    with the same matrix and the same dimensions, but it applies the
    operations to the data and builds the ``Qobj`` once, with cached
    dimensions: 17 us instead of 70 us for the two extensions of a commutator
    of operators of 2-3 sites.

    Parameters
    ----------
    operator : qutip.Qobj
        A square operator.
    prefactor : complex
        The factor that multiplies the operator.
    identities : sequence of qutip.Qobj
        Operators that are appended, in this order, to the tensor product.
    shuffle : sequence of int, optional
        The order of the subsystems of the result: ``result.permute(shuffle)``.

    """
    if (
        _Dimensions is None
        or operator.type != "oper"
        or any(identity.type != "oper" for identity in identities)
    ):
        result = operator * prefactor
        if identities:
            result = _qutip_tensor(result, *identities)
        return result if shuffle is None else result.permute(list(shuffle))
    data = operator.data
    if prefactor != 1:
        data = _qutip_data.mul(data, prefactor)
    dims = list(operator.dims[0])
    for identity in identities:
        data = _qutip_data.kron(data, identity.data)
        dims.extend(identity.dims[0])
    if shuffle is not None:
        order = list(shuffle)
        data = _qutip_data.permute.dimensions(data, dims, order)
        dims = [dims[pos] for pos in order]
    isherm = operator.isherm if prefactor.imag == 0 else None
    return _Qobj(data, dims=_square_dimensions(tuple(dims)), isherm=isherm, copy=False)


def ishermitian(array: np.ndarray):
    """Determine if the array is hermitian."""
    return np.allclose(array, array.T.conj())


def _to_array(op) -> np.ndarray:
    """Convert a local operator to np.ndarray complex128.

    Accepts:
      - np.ndarray  → return a C-contiguous copy of type complex128
      - qutip.Qobj  → get a dense matrix representation via `.full()`
      - int / float / complex → error (should be handled as prefactors)
    """
    if isinstance(op, np.ndarray):
        return np.asarray(op, dtype=complex, order="C")
    if isinstance(op, _Qobj):
        return np.asarray(op.full(), dtype=complex, order="C")
    raise TypeError(
        f"Local operators must be np.ndarray o qutip.Qobj, " f"got {type(op)}"
    )


def data_element_iterator(data) -> Iterator:
    """Walk over data elements."""

    def do_dense():
        """Yield the non-zero ``(i, j, value)`` entries of dense data."""
        arr = data.as_ndarray() if hasattr(data, "as_ndarray") else data.to_array()
        dim_i, dim_j = arr.shape
        for i in range(dim_i):
            for j in range(dim_j):
                v = arr[i, j]
                if v != 0:
                    yield (i, j, v)

    # Backward compatibility v5.0 and v5.1
    def do_dia_5_0(data_dia):
        """Yield the non-zero entries of diagonal data (QuTiP 5.0 and 5.1)."""
        data = data_dia.as_scipy()
        dim_i, dim_j = data.shape
        for offset, diag_data in zip(data.offsets, data.data):
            if offset < 0:
                for j_pos, value in enumerate(diag_data):
                    i_pos = j_pos - offset
                    if i_pos >= dim_i:
                        break
                    yield (
                        i_pos,
                        j_pos,
                        value,
                    )
            else:
                for i_pos, value in enumerate(diag_data):
                    j_pos = i_pos + offset
                    if j_pos >= dim_j:
                        break
                    yield (
                        i_pos,
                        j_pos,
                        value,
                    )

    def do_dia_5_2(data_dia):
        """Yield the non-zero entries of diagonal-format data (QuTiP 5.2 layout)."""
        data = data_dia.as_scipy()
        dim_i, _ = data.shape
        for offset, diag_data in zip(data.offsets, data.data):
            if offset < 0:
                for j_pos, value in enumerate(diag_data):
                    i_pos = j_pos - offset
                    if i_pos >= dim_i:
                        break
                    yield (
                        i_pos,
                        j_pos,
                        value,
                    )
            else:
                for indx, value in enumerate(diag_data[offset:]):
                    i_pos = indx
                    j_pos = i_pos + offset
                    yield (
                        i_pos,
                        j_pos,
                        value,
                    )

    # Diagonal format
    if hasattr(data, "num_diag"):
        if qutip_version < parse_version("5.2.0"):
            yield from do_dia_5_0(data)
        # For 5.2
        else:
            yield from do_dia_5_2(data)
    elif hasattr(data, "as_scipy"):
        data = data.as_scipy()
        if hasattr(data, "tocoo"):
            coo = data.tocoo()
            for i, j, v in zip(coo.row, coo.col, coo.data):
                yield (i, j, v)
        else:
            # Fallback: try nonzero and data.data
            try:
                i_ind, j_ind = data.nonzero()
                for idx, i_val in enumerate(i_ind):
                    yield (i_val, j_ind[idx], data.data[idx])
            except Exception:
                # Last resort: try dense
                yield from do_dense()
    else:
        yield from do_dense()


def data_get_coeff(data, i_idx, j_idx):
    """Access to a matrix entry."""
    if hasattr(data, "num_diag"):
        data_sp = data.as_scipy()
        offset = j_idx - i_idx
        offsets = data_sp.offsets
        if offset not in offsets:
            return 0
        return data_sp.diagonal(offset)[j_idx]
    if hasattr(data, "as_scipy"):
        return data.as_scipy()[i_idx, j_idx]
    return data.as_ndarray()[i_idx, j_idx]


def data_get_type(data) -> type:
    """Get the type of the elements in data."""
    if hasattr(data, "as_scipy"):
        return data.as_scipy().dtype
    return data.as_ndarray().dtype


def data_is_diagonal(data) -> bool:
    """Check if data is diagonal."""
    if hasattr(data, "num_diag"):
        if data.num_diag == 0:
            return True
        if data.num_diag > 1:
            return False
        offsets = data.as_scipy().offsets
        return bool(offsets[0] == 0)
    if hasattr(data, "as_scipy"):
        data = data.as_scipy()
        if data.nnz == 0:
            return True
        return all(a == b for a, b in zip(*data.nonzero()))
    if hasattr(data, "as_ndarray"):
        data = data.as_ndarray()
    dim_i, dim_j = data.shape
    return not any(
        data[i_idx, j_idx]
        for i_idx in range(dim_i)
        for j_idx in range(dim_j)
        if i_idx != j_idx
    )


def data_is_zero(data) -> bool:
    """Check if the matrix is empty."""
    if hasattr(data, "num_diag"):
        return data.num_diag == 0
    if hasattr(data, "as_scipy"):
        return data.as_scipy().nnz == 0
    return np.count_nonzero(data.as_ndarray()) == 0


def scalar_value(data):
    """If data is a scalar matrix, return any of its diagonal elements.

    Otherwise, return `None`
    """
    dim1, _ = data.shape
    if hasattr(data, "num_diag"):
        if data.num_diag == 0:
            return 0.0
        if data.num_diag > 1:
            return None
        data = data.as_scipy()
        offsets = data.offsets
        if bool(offsets[0] != 0):
            return None
        diagonal = data.diagonal(0)
        scalar = diagonal[0]
        return (
            scalar
            if len(diagonal) == dim1 and all(elem == scalar for elem in diagonal)
            else None
        )

    if hasattr(data, "as_scipy"):
        data = data.as_scipy()
        if data.nnz == 0:
            return 0.0
        try:
            if not all(a == b for a, b in zip(*data.nonzero())):
                return None
            dim = data.shape[0]
            data = data.data
            scalar = data[0]
            return (
                scalar
                if len(data) == dim and all(value == scalar for value in data)
                else None
            )
        except ValueError:
            a00 = data[0, 0]
            for i in range(dim1):
                for j in range(dim1):
                    if i == j:
                        if data[i, i] != a00:
                            return None
                    else:
                        if data[i, i]:
                            return None
            return a00

    # Must be dense...
    if hasattr(data, "as_ndarray"):
        data = data.as_ndarray()
    dim_i, dim_j = data.shape
    if any(
        data[i_idx, j_idx]
        for i_idx in range(dim_i)
        for j_idx in range(dim_j)
        if i_idx != j_idx
    ):
        return None
    scalar = data[0, 0]
    return scalar if all(scalar == data[i, i] for i in range(data.shape[0])) else None


if qutip_version < parse_version("5.2.0"):

    def fast_tensor(*factors):
        """
        Compute a fast tensor product using a CSR representation.

        If some of the factors are not in Dense representation, convert
        everything to CSR to speedup the computation.
        """
        return _qutip_tensor(*factors)

else:

    def fast_tensor(*factors):
        """Compute a fast tensor product using a CSR representation."""
        if all(isinstance(factor.data, _Qutip_Dense) for factor in factors):
            return _qutip_tensor(*factors)
        return _qutip_tensor((factor.to(_Qutip_CSR) for factor in factors))


def data_has_nan(data) -> bool:
    """Check if data has `nan` entries."""
    for _, _, val in data_element_iterator(data):
        if not val == val:
            return True
    return False


def data_is_scalar(data) -> bool:
    """Check if data is a multiple of the identity matrix."""
    return scalar_value(data) is not None


def is_empty_op(op) -> bool:
    """Check if op is an sparse operator without non-zero elements."""
    if isinstance(op, complex):
        return op == 0

    if getattr(op, "prefactor", 1) == 0:
        return True

    if hasattr(op, "nonzero"):
        return len(op.nonzero()) == 0

    if hasattr(op, "data"):
        return data_is_zero(op.data)

    if hasattr(op, "operator_qutip"):
        return is_empty_op(op.operator_qutip)
    if any(is_empty_op(factor) for factor in getattr(op, "site_factors", {}).values()):
        return True
    return False


def hermitian_part(op: _Qobj, tol=None) -> _Qobj:
    """Return the hermitian part of the operator `op`."""
    if op.isherm:
        return op
    return (op + op.dag()).tidyup(tol) * 0.5


def is_diagonal_op(op: _Qobj | np.ndarray) -> bool:
    """Check if a ``Qobj`` operator is diagonal."""
    if isinstance(op, np.ndarray):
        return data_is_diagonal(op)
    return data_is_diagonal(op.data)


def is_scalar_op(op: _Qobj) -> bool:
    """Check if op is a multiple of the identity operator."""
    if isinstance(op, _Qobj):
        return data_is_scalar(op.data)
    return data_is_scalar(op)


def isnan_qutip(op: _Qobj) -> bool:
    """Check if a ``Qobj`` operator has ``nan`` entries."""
    return data_has_nan(op.data)


def norm(
    op: _Qobj,
    ord: Optional[int | str | float] = None,
    axis: Optional[int | Tuple[int, int]] = None,
    keepdims: bool = False,
    check_finite: bool = True,
):
    """Compute the norm of `op` by converting it to a numpy.array.

    Parameters
    ----------
    a : array_like
        Input array. If `axis` is None, `a` must be 1-D or 2-D, unless `ord`
        is None. If both `axis` and `ord` are None, the 2-norm of
        ``a.ravel`` will be returned.
    ord : {int, inf, -inf, 'fro', 'nuc', None}, optional
        Order of the norm (see table under ``Notes``). inf means NumPy's
        `inf` object.
    axis : {int, 2-tuple of ints, None}, optional
        If `axis` is an integer, it specifies the axis of `a` along which to
        compute the vector norms. If `axis` is a 2-tuple, it specifies the
        axes that hold 2-D matrices, and the matrix norms of these matrices
        are computed. If `axis` is None then either a vector norm (when `a`
        is 1-D) or a matrix norm (when `a` is 2-D) is returned.
    keepdims : bool, optional
        If this is set to True, the axes which are normed over are left in the
        result as dimensions with size one. With this option the result will
        broadcast correctly against the original `a`.

    check_finite : bool, optional
        Whether to check that the input matrix contains only finite numbers.
        Disabling may give a performance gain, but may result in problems
        (crashes, non-termination) if the inputs do contain infinities or NaNs.

    Returns
    -------
    n : float or ndarray
        Norm of the matrix or vector(s).

    Notes
    -----
    ``ord`` is interpreted as:

    =====  ============================  ==========================
    ord    norm for matrices             norm for vectors
    =====  ============================  ==========================
    None   Frobenius norm                2-norm
    'fro'  Frobenius norm                --
    'nuc'  nuclear norm                  --
    inf    max(sum(abs(a), axis=1))      max(abs(a))
    -inf   min(sum(abs(a), axis=1))      min(abs(a))
    0      --                            sum(a != 0)
    1      max(sum(abs(a), axis=0))      as below
    -1     min(sum(abs(a), axis=0))      as below
    2      2-norm (largest sing. value)  as below
    -2     smallest singular value       as below
    other  --                            sum(abs(a)**ord)**(1./ord)
    =====  ============================  ==========================

    See also ``scipy.linalg.norm``.

    """
    if isinstance(op, _Qobj):
        if is_empty_op(op):
            return 0.0

        data = op.data
        if op.isbra or op.isket:
            return _scipy_norm(data.to_array(), ord, axis, keepdims, check_finite)
        assert op.isoper, "op is not valid."
        return _scipy_norm(data.to_array(), ord, axis, keepdims, check_finite)
    else:
        data = op
        return _scipy_norm(data, ord, axis, keepdims, check_finite)


def reshape_qutip_data(data, dims, bs=1) -> np.ndarray:
    """
    Reshape tensor indices.

    Reshape the data representing an operator with dimensions
    dims = [[dim1, dim2,...],[dim1, dim2,...]]
    as an array with shape
    dims' = [[dim1,dim1],[dim2,dim3,... dim2,dim3,...]].
    """
    data_type = data_get_type(data)

    dim_1 = reduce(lambda x, y: x * y, dims[:bs])
    dim_2 = int(data.shape[0] / dim_1)
    rows, cols, values = _data_entries(data)
    # Reshape the operator
    i_idx, k_idx = np.divmod(rows, dim_2)
    j_idx, l_idx = np.divmod(cols, dim_2)
    new_data: np.ndarray = _np_zeros(
        (
            dim_1**2,
            dim_2**2,
        ),
        dtype=data_type,
    )
    new_data[dim_1 * i_idx + j_idx, dim_2 * k_idx + l_idx] = values
    return new_data


def _data_entries(data) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the arrays ``(rows, cols, values)`` with the entries of ``data``.

    Sparse and dense data are read without a loop over the elements. Diagonal
    data, whose layout depends on the version of QuTiP, is read with
    :func:`data_element_iterator`.
    """
    if not hasattr(data, "num_diag"):
        if hasattr(data, "as_scipy"):
            scipy_data = data.as_scipy()
            if hasattr(scipy_data, "tocoo"):
                coo = scipy_data.tocoo()
                return coo.row, coo.col, coo.data
        else:
            to_array = getattr(data, "as_ndarray", None) or data.to_array
            array = to_array()
            rows, cols = np.nonzero(array)
            return rows, cols, array[rows, cols]
    entries = list(data_element_iterator(data))
    if not entries:
        empty = np.zeros(0, dtype=int)
        return empty, empty, np.zeros(0, dtype=complex)
    rows, cols, values = zip(*entries)
    return np.array(rows), np.array(cols), np.array(values)


#: Matrices smaller than this are decomposed directly with LAPACK.
_GRAM_SVD_MIN_SIZE = 2**16
#: The Gram matrix is used if the larger dimension is at least this many
#: times the smaller one.
_GRAM_SVD_MIN_ASPECT = 16
#: Singular values below ``rtol`` times the largest one are not reliable when
#: they are computed from the Gram matrix.
_GRAM_SVD_RTOL = 1e-6


def _thin_svd(
    matrix: np.ndarray,
    min_size: int = _GRAM_SVD_MIN_SIZE,
    min_aspect: float = _GRAM_SVD_MIN_ASPECT,
    rtol: float = _GRAM_SVD_RTOL,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the thin SVD ``matrix = u @ diag(s) @ vh``.

    For matrices with at least ``min_size`` elements that are much longer
    than wide (or the other way around), the singular values and vectors are
    obtained from the eigendecomposition of the small Gram matrix
    ``matrix^H @ matrix``, which is much faster than decomposing the whole
    matrix. Squaring the matrix loses the singular values smaller than
    ``~1e-8`` times the largest one, so if the smallest singular value is
    below ``rtol`` times the largest one, or in any other case, the result
    of :func:`scipy.linalg.svd` is returned.

    Parameters
    ----------
    matrix : numpy.ndarray
        The matrix to decompose, with shape ``(m, n)``.
    min_size : int, optional
        Minimum number of elements to use the Gram matrix.
    min_aspect : float, optional
        Minimum ratio between the larger and smaller dimensions to use the
        Gram matrix.
    rtol : float, optional
        Relative threshold for the smallest singular value to trust the Gram
        matrix.

    Returns
    -------
    (numpy.ndarray, numpy.ndarray, numpy.ndarray)
        The arrays ``u`` with shape ``(m, k)``, ``s`` with shape ``(k,)`` and
        ``vh`` with shape ``(k, n)``, with ``k = min(m, n)`` and ``s`` in
        decreasing order.

    """
    rows, cols = matrix.shape
    short, long = min(rows, cols), max(rows, cols)
    if matrix.size < min_size or long < min_aspect * short:
        return _svd(matrix, full_matrices=False, overwrite_a=True)

    if rows < cols:
        # matrix = (matrix^T)^T, and the transposed factors are unitary.
        u_mat, s_vals, vh_mat = _thin_svd(matrix.T, 0, min_aspect, rtol)
        return vh_mat.T, s_vals, u_mat.T

    eigvals, eigvecs = np.linalg.eigh(matrix.conj().T @ matrix)
    eigvals, eigvecs = eigvals[::-1], eigvecs[:, ::-1]
    s_vals = np.sqrt(np.clip(eigvals, 0, None))
    if not s_vals[0] > 0 or s_vals[-1] < rtol * s_vals[0]:
        return _svd(matrix, full_matrices=False, overwrite_a=True)
    return (matrix @ eigvecs) / s_vals, s_vals, eigvecs.conj().T


def schmidt_dec_first_rest_qutip_operator(
    operator: _Qobj, tol: float = 1e-10
) -> Tuple[List[_Qobj], ...]:
    """
    Decompose an operator as a sum of tensor products.

    Decompose a qutip operator acting over H_1 (x) H_2 (x) H_3 (x) as a sum
    of terms of the form Q_{k} (x) Rest_{k}.
    """
    dims = operator.dims[0]
    if len(dims) < 2:
        return ([operator],)
    data = operator.data
    dim_1 = dims[0]
    dim_2 = int(data.shape[0] / dim_1)
    dims_1 = [[dim_1], [dim_1]]
    dims_2 = [dims[1:], dims[1:]]
    u_mat, s_mat, vh_mat = _thin_svd(reshape_qutip_data(data, dims, 1))
    ops_1 = [
        _Qobj(
            (s * u_mat[:, i].reshape(dim_1, dim_1)),
            dims=dims_1,
            copy=False,
        )
        for i, s in enumerate(s_mat)
        if s > tol
    ]
    ops_2 = [
        _Qobj((vh_mat_row.reshape(dim_2, dim_2)), dims=dims_2, copy=False)
        for vh_mat_row, s in zip(vh_mat, s_mat)
        if s > tol
    ]
    return ops_1, ops_2


def schmidt_dec_first_rest_qutip_operator_hermitian(
    operator: _Qobj, tol: float = 1e-10
) -> Tuple[List[_Qobj], ...]:
    """
    Decompose an hermitian operator as a sum of tensor products.

    Decompose a hermitian qutip operator acting over H_1 (x) H_2 (x) H_3
    (x) as a sum of terms of the form Q_{k} (x) Rest_{k}.
    """
    opsh_1 = []
    opsh_2 = []
    ops_1, *rest = schmidt_dec_first_rest_qutip_operator(operator, tol)
    if not rest:
        return (ops_1,)
    ops_2 = rest[0]

    # First, remove pairs of non-hermitian terms whose
    # sum is hermitian:
    candidates = [i for i, op_1 in enumerate(ops_1) if not op_1.isherm]
    remove_me = []
    while candidates:
        src = candidates.pop()
        op_1 = ops_1[src]
        for tgt in candidates:
            if data_is_zero(((ops_1[tgt].dag() - op_1).tidyup(tol)).data):
                remove_me.append(tgt)
                candidates.remove(tgt)
                ops_1[src] = op_1 * 2
                break

    ops_1 = [op_1 for pos, op_1 in enumerate(ops_1) if pos not in remove_me]
    ops_2 = [op_2 for pos, op_2 in enumerate(ops_2) if pos not in remove_me]

    # Process products of hermitian terms
    for op_1, op_2 in zip(ops_1, ops_2):
        if op_1.isherm:
            opsh_1.append(op_1)
            opsh_2.append(hermitian_part(op_2, tol))
            continue

        op_1h = hermitian_part(op_1, tol)
        if data_is_zero(op_1h.data):
            continue
        op_2h = hermitian_part(op_2, tol)
        opsh_1.append(op_1h)
        opsh_2.append(op_2h)

    # process products of anti-hermitian terms
    for op_1, op_2 in zip(ops_1, ops_2):
        if op_1.isherm:
            continue
        op_1h = hermitian_part(op_1 * 1j, tol)
        if data_is_zero(op_1h.data):
            continue
        op_2h = hermitian_part(op_2 * (-1j), tol)
        opsh_1.append(op_1h)
        opsh_2.append(op_2h)

    return opsh_1, opsh_2


def schmidt_dec_rest_last_qutip_operator(
    operator: _Qobj, tol: float = 1e-10
) -> Tuple[List[_Qobj], ...]:
    """Decompose a qutip operator acting over H_1 (x) H_2 (x) ...

    (x) H_n (x) as a sum of terms of the form Rest_{k} (x)  Q_{k}
    """
    dims = operator.dims[0]
    if len(dims) < 2:
        return ([operator],)
    data = operator.data
    dim_2 = dims[-1]
    dim_1 = int(data.shape[0] / dim_2)
    dims_1 = [dims[:-1], dims[:-1]]
    dims_2 = [[dim_2], [dim_2]]
    u_mat, s_mat, vh_mat = _thin_svd(reshape_qutip_data(data, dims, -1))
    ops_1 = [
        _Qobj(
            (s * u_mat[:, i].reshape(dim_1, dim_1)),
            dims=dims_1,
            copy=False,
        )
        for i, s in enumerate(s_mat)
        if s > tol
    ]
    ops_2 = [
        _Qobj((vh_mat_row.reshape(dim_2, dim_2)), dims=dims_2, copy=False)
        for vh_mat_row, s in zip(vh_mat, s_mat)
        if s > tol
    ]
    return ops_1, ops_2


def schmidt_dec_rest_last_qutip_operator_hermitian(
    operator: _Qobj, tol: float = 1e-10
) -> Tuple[List[_Qobj], ...]:
    """
    Decompose an hermitian operator as a sum of tensor products.

    Decompose a qutip operator acting over H_1 (x) H_2 (x) H_3 (x) as a sum
    of terms of the form Q_{k} (x) Rest_{k}.
    """
    opsh_1 = []
    opsh_2 = []
    ops_1, *rest = schmidt_dec_rest_last_qutip_operator(operator, tol)
    if not rest:
        return (ops_1,)
    ops_2 = rest[0]

    # First, remove pairs of non-hermitian terms whose
    # sum is hermitian:
    candidates = [i for i, op_2 in enumerate(ops_2) if not op_2.isherm]
    remove_me = []
    while candidates:
        src = candidates.pop()
        op_2 = ops_2[src]
        for tgt in candidates:
            if data_is_zero(((ops_2[tgt].dag() - op_2).tidyup(tol)).data):
                remove_me.append(tgt)
                candidates.remove(tgt)
                ops_2[src] = op_2 * 2
                break

    ops_1 = [op_1 for pos, op_1 in enumerate(ops_1) if pos not in remove_me]
    ops_2 = [op_2 for pos, op_2 in enumerate(ops_2) if pos not in remove_me]

    for op_1, op_2 in zip(ops_1, ops_2):
        if op_2.isherm:
            opsh_1.append(hermitian_part(op_1, tol))
            opsh_2.append(op_2)
            continue

        op_2h = hermitian_part(op_2, tol)
        if data_is_zero(op_2h.data):
            continue
        op_1h = hermitian_part(op_1)
        opsh_1.append(op_1h)
        opsh_2.append(op_2h)

    for op_1, op_2 in zip(ops_1, ops_2):
        if op_2.isherm:
            continue
        op_2h = hermitian_part(op_2 * 1j, tol)
        if data_is_zero(op_2h.data):
            continue
        op_1h = hermitian_part(op_1 * (-1j), tol)
        opsh_1.append(op_1h)
        opsh_2.append(op_2h)

    return opsh_1, opsh_2


# Relative tolerances for the fast path of fast_logm.
_FAST_LOGM_HERMITICITY_RTOL = 1e-12
_FAST_LOGM_CONDITION_RTOL = 1e-8


def fast_logm(matrix: np.ndarray) -> np.ndarray:
    """Compute the matrix logarithm of a small matrix.

    For Hermitian, positive definite and well conditioned matrices (like
    the local factors of a product density operator) the logarithm is
    computed from the eigendecomposition, which is about two orders of
    magnitude faster than ``scipy.linalg.logm`` for the small blocks used
    in QALMA. In any other case (non-Hermitian, singular or nearly singular
    matrices, which ``scipy`` regularizes in its own way), it falls back
    to ``scipy.linalg.logm``, so the results do not change.

    Parameters
    ----------
    matrix : numpy.ndarray
        A square matrix.

    Returns
    -------
    numpy.ndarray
        The matrix logarithm of ``matrix``.

    """
    arr = np.asarray(matrix)
    if arr.ndim == 2 and arr.shape[0] == arr.shape[1] and arr.shape[0] > 0:
        scale = np.max(np.abs(arr))
        if scale > 0 and (
            np.max(np.abs(arr - arr.conj().T)) <= _FAST_LOGM_HERMITICITY_RTOL * scale
        ):
            evals, evecs = _eigh(arr)
            if evals[0] > 0 and evals[0] > _FAST_LOGM_CONDITION_RTOL * evals[-1]:
                return (evecs * np.log(evals)) @ evecs.conj().T
    return _scipy_logm(arr)


def to_qobj(array: np.ndarray, atol: float = 1e-12) -> _Qobj:
    """Build a _Qobj directly from a dense 2D array.

    The entries with absolute value below ``atol`` are set to zero. Small
    matrices, and matrices with zero entries, are stored as CSR; the others
    as dense.

    The array can have any numeric dtype and memory layout, and it is not
    modified. The constructors ``fast_from_scipy`` and ``fast_from_numpy``
    of QuTiP read the buffer as ``complex128`` without any check, so the
    data is always converted to a C-contiguous ``complex128`` copy first.
    """
    data = np.array(array, dtype=np.complex128, order="C", copy=True)
    if data.ndim != 2:
        raise ValueError(f"expected a 2D array, not one of shape {data.shape}.")
    shape = data.shape
    dims = [[d] for d in shape]
    zero_pos = np.abs(data) < atol
    if shape[0] < 64 or np.count_nonzero(zero_pos):
        data[zero_pos] = 0
        return _Qobj(_fast_from_scipy(_sp_csr_matrix(data)), dims=dims, copy=False)
    return _Qobj(_fast_from_numpy(data), dims=dims, copy=False)


def decompose_qutip_operator(
    operator: _Qobj, tol: float = 1e-10, hermitian: bool = False
) -> List[Tuple]:
    r"""Decompose a qutip operator into a sum of tensor products.

    Decomposes ``operator`` acting on :math:`H_1 \otimes H_2 \otimes \cdots`
    into a list of tuples ``(q1, q2, ...)`` such that
    ``operator \approx \Sigma_k q_1^k \otimes q_2^k \otimes \ldots``.

    Parameters
    ----------
    operator : qutip.Qobj
        The operator to decompose.
    tol : float, optional
        Schmidt coefficients below this threshold are discarded.
    hermitian : bool, optional
        If ``True``, use the Hermitian-aware Schmidt decomposition
        (:func:`schmidt_dec_first_rest_qutip_operator_hermitian`) so that
        all factors in the output are Hermitian operators.  Default is
        ``False``.

    Returns
    -------
    list of tuple of qutip.Qobj
        Each tuple is one tensor-product term in the decomposition.
    """
    _dec = (
        schmidt_dec_first_rest_qutip_operator_hermitian
        if hermitian
        else schmidt_dec_first_rest_qutip_operator
    )
    dims = operator.dims[0]
    ops_1, *rest = _dec(operator, tol)
    if len(rest) == 0:
        return [(op_l,) for op_l in ops_1]
    ops_2 = rest[0]
    if not ops_1:
        return []
    if len(dims) < 3:
        return list(zip(ops_1, ops_2))
    ops_2_factors = [
        decompose_qutip_operator(op2, tol, hermitian=hermitian) for op2 in ops_2
    ]
    result = [
        (op1,) + tuple(op_2 for op_2 in factors)
        for op1, op21_factors in zip(ops_1, ops_2_factors)
        for factors in op21_factors
    ]
    return result if result else []


def decompose_qutip_operator_hermitian(
    operator: _Qobj, tol: float = 1e-10
) -> List[Tuple]:
    """Decompose a Hermitian qutip operator into Hermitian tensor-product terms.

    Convenience alias for :func:`decompose_qutip_operator` with
    ``hermitian=True``.
    """
    return decompose_qutip_operator(operator, tol, hermitian=True)


def get_proper_spaces(spectrum: Iterable) -> List[List[int]]:
    """
    Find the proper space of each eigenvalue.

    Given a diagonal operator, this function finds the proper spaces
    associated to each eigenvalue.
    """
    sectors_dict: Dict[Real, List[int]] = {}
    for idx, sector in enumerate(spectrum):
        sectors_dict.setdefault(np.real(sector), []).append(idx)
    return list(sectors_dict.values())


def reduce_to_proper_spaces(operator: _Qobj, observable: _Qobj) -> _Qobj:
    """
    Reduce operator to a block diagonal operator on each sector.

    If ``observable`` is of the form

    .. code-block:: python

        Q =  sum_i  lambda_i Pi_i

    with ``Pi_i`` a set of orthogonal projectors,
    for an ``operator`` ``T``, this function returns

    .. code-block:: python

        Delta(T) = sum_i  Pi_i T P_i


    """
    # TODO: consider extend for the case of non-diagonal observables
    assert observable.isherm

    def build_proj_data(old_data, spectrum):
        """Keep the blocks of ``old_data`` within each eigenspace of ``spectrum``."""
        proj_data = np.zeros(operator.shape, dtype=full_operator.dtype)
        for sector in get_proper_spaces(spectrum):
            for i in sector:
                for j in sector:
                    proj_data[i, j] = old_data[i, j]
        return proj_data

    is_diag = data_is_diagonal(observable.data)
    full_operator = operator.full()
    if is_diag:
        spectrum = observable.diag()
        new_data = build_proj_data(full_operator, spectrum)
    else:
        spectrum, unitary = _eigh(observable.full())
        unitary_dag = unitary.T.conj()
        full_operator = unitary_dag @ full_operator @ unitary
        new_data = build_proj_data(full_operator, spectrum)
        new_data = unitary @ new_data @ unitary_dag

    return _Qobj(
        # fast_from_numpy reads the buffer as complex128 without checks
        _fast_from_numpy(np.ascontiguousarray(new_data, dtype=np.complex128)),
        dims=operator._dims,
        isherm=operator.isherm,
        isunitary=False,
        copy=False,
        # dtype=operator.dtype, # Not supported in Qutip <5.2
    )


#: Largest dimension for which the exponential of a Hermitian operator is
#: computed by diagonalizing it (see :func:`safe_exp_and_normalize`). For the
#: operators of the time evolution (dense, 128 x 128) the diagonalization takes
#: 2.6 ms and ``Qobj.expm`` 27 to 40 ms; at 1024 x 1024 it is still faster
#: (1.2 s against 1.7 s).
MAX_EIGH_EXP_DIM = 1024


def _exp_and_normalize_hermitian(operator: _Qobj) -> Optional[Tuple[_Qobj, float]]:
    """Exponential of a Hermitian operator from its eigendecomposition.

    Returns ``None`` if the diagonalization fails (the caller uses the general
    algorithm then).
    """
    try:
        values, vectors = np.linalg.eigh(operator.full())
    except np.linalg.LinAlgError:
        return None
    shift = values[-1]
    weights = np.exp(values - shift)
    trace = weights.sum()
    matrix = (vectors * (weights / trace)) @ vectors.conj().T
    result = _Qobj(
        # fast_from_numpy reads the buffer as complex128 without checks
        _fast_from_numpy(np.ascontiguousarray(matrix, dtype=np.complex128)),
        dims=operator._dims,
        isherm=True,
        isunitary=False,
        copy=False,
    )
    return result, np.log(trace) + shift


def safe_exp_and_normalize(operator: _Qobj) -> Tuple[_Qobj, float]:
    """
    Compute the exponential of a ``Qobj`` operator avoiding overflows.

    Compute the decomposition of exp(operator) as rho*exp(f)
    with f = Tr[exp(operator)], for operator a Qutip operator.

    A Hermitian operator of dimension up to ``MAX_EIGH_EXP_DIM`` is
    exponentiated from its eigendecomposition (the result agrees with
    ``Qobj.expm`` to rounding, and is returned as a dense ``Qobj``).

    operator: Qobj

    result: Tuple[Qobj, float]
         (exp(operator)/f , f)

    """
    assert isinstance(operator, _Qobj)
    if 0 < operator.shape[0] <= MAX_EIGH_EXP_DIM and operator.isherm:
        result = _exp_and_normalize_hermitian(operator)
        if result is not None:
            return result
    num_eigvals = min(3, operator.shape[0])
    try:
        k_0 = max(
            np.real(
                operator.eigenenergies(sparse=True, sort="high", eigvals=num_eigvals)
            )
        )
    except np.linalg.LinAlgError as err_la:
        logger.warning(err_la)
        k_0 = 0
    except _ArpackNoConvergence as err_arpack:
        logger.warning(
            "Convergence failed. try with "
            f"{type(err_arpack.eigenvalues)}-> {err_arpack.eigenvalues}"
        )
        k_0 = (
            max(np.real(x) for x in err_arpack.eigenvalues)
            if len(err_arpack.eigenvalues)
            else 0.0
        )
    except _ArpackError:
        return operator * 0 + 1, 0

    op_exp = (operator - k_0).expm()
    op_exp_tr = op_exp.tr()
    op_exp = op_exp * (1.0 / op_exp_tr)
    k_0 = np.log(op_exp_tr) + k_0
    return op_exp, k_0
