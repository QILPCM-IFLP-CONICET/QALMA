"""Basis of Operator metric sub-spaces."""

import logging
from typing import Callable, Iterable, List, Optional, Tuple, cast

import numpy as np
from numpy.linalg import LinAlgError, cholesky, inv
from numpy.typing import NDArray
from scipy.linalg import expm as _linalg_expm

from qalma.operators.arithmetic import SumOperator
from qalma.operators.basic import Operator
from qalma.operators.functions import commutator
from qalma.scalarprod.build import fetch_hs_scalar_product
from qalma.scalarprod.gram import gram_matrix, merge_gram_matrices
from qalma.scalarprod.utils import find_linearly_independent_rows
from qalma.settings import QALMA_TOLERANCE

logger = logging.getLogger(__name__)

__all__ = ["OperatorBasis", "HierarchicalOperatorBasis"]


class OperatorBasis:
    """
    Operator Basis.

    Represent a basis of a subspace of the operator algebra with a
    metric given by a scalar product function.

    If a generator is given, the basis stores an array hij, which
    defines the evolution of the coefficients `coeff_a` in the
    expansion of an operator $K$

    K = sum_a coeff_a(t) Q_a

    in a way that Q

    dK
    -- = -i [H, K]
    dt

    The __add__ operator allows to extend the basis by adding
    more operators.
    """

    operator_basis: Tuple[Operator, ...]
    sp: Callable
    generator: Optional[Operator]
    gram: NDArray
    gram_inv: NDArray
    errors: np.ndarray
    gen_matrix: np.ndarray

    def __init__(
        self,
        operators: Tuple[Operator, ...],
        generator: Optional[Operator] = None,
        sp: Optional[Callable] = None,
        n_body_projection: Callable = lambda x: x,
        precomputed_tensors: Optional[dict] = None,
    ):

        if generator is not None:
            if generator.isherm:
                generator = generator * 1j
            self.generator = cast(Operator, generator).simplify()
        else:
            self.generator = None

        if sp is None:
            sp = fetch_hs_scalar_product()

        self.sp = sp

        if n_body_projection is not None:
            operators = tuple((n_body_projection(op_b) for op_b in operators))

        self.operator_basis = operators

        if precomputed_tensors is not None:
            # Directly inject precomputed tensors (no recomputation)
            self.gram = precomputed_tensors["gram"]
            self.gram_inv = precomputed_tensors["gram_inv"]
            self.errors = precomputed_tensors["errors"]
            self.gen_matrix = precomputed_tensors["gen_matrix"]
            self._hij = precomputed_tensors["hij"]
        else:
            self.build_tensors()

    def __add__(self, other_basis):
        """Add two basis."""
        return append_basis(self, other_basis)

    def __radd__(self, other_basis):
        """Add two basis."""
        return prepend_basis(self, other_basis)

    def __repr__(self):
        """Build a repr str."""
        result = "Basis in the "
        result += f"{max(op.n_body_sector() for op in self.operator_basis)}"
        result += "-body sector"
        result += "\n" + f"  dimension: {len(self.operator_basis)}"
        result += "\n" + f"  gram:\n {self.gram}\n"
        if hasattr(self, "_hij"):
            result += "\n" + f"  hij:\n {self._hij}\n"
        if hasattr(self, "gen_matrix"):
            result += "\n" + f"  gen matrix:\n {self.gen_matrix}\n"
        if hasattr(self, "errors"):
            result += "\n" + f"  errors: {self.errors}"
        return result

    def build_tensors(
        self, generator: Optional[Operator] = None, sp: Optional[Callable] = None
    ):
        """
        Build the internal tensors.

        Build the arrays required to compute projections, expansions and evolutions.

        Parameters
        ----------
        generator : Optional[Operator], optional
            The operator that generates the evolution. The default is None.
        sp : Optional[Callable], optional
            A scalar product. The default is None.

        Raises
        ------
        ValueError
            Raised if the basis elements does not span a non-trivial subspace.

        """
        if generator is not None:
            self.generator = generator
        else:
            generator = self.generator
        if sp is not None:
            self.sp = sp
        else:
            sp = self.sp

        operator_basis = self.operator_basis

        gram = gram_matrix(list(operator_basis), self.sp)

        # Cholesky decomposition
        # G = L . L^\dagger
        while operator_basis:
            try:
                threshold = 0.25 * max(
                    QALMA_TOLERANCE,
                    1e-3 * min(row[i] for i, row in enumerate(gram)),
                )
                l_gram = cholesky(gram)
                if all(abs(row[i]) >= threshold for i, row in enumerate(l_gram)):
                    break
            except LinAlgError:
                pass

            li_indx = find_linearly_independent_rows(gram, tol=threshold)
            logger.warning(
                (
                    "using a non-independent set of operators. "
                    "Reduce it to a linearly independent set %s..."
                ),
                li_indx,
            )

            operator_basis_it = (operator_basis[i] for i in li_indx)
            operator_basis = tuple((op_b for op_b in operator_basis_it if op_b))
            gram = np.array([[gram[i, j] for i in li_indx] for j in li_indx])

            if not operator_basis:
                raise ValueError("No linear independent elements.")

            self.operator_basis = operator_basis

        self.gram = gram
        # G^{-1} = (L^{-1})^\dagger . L^{-1}
        l_inv = inv(l_gram)
        self.gram_inv = l_inv.T @ l_inv
        if self.generator is None:
            return

        size = len(operator_basis)
        hij = np.zeros(
            (
                size,
                size,
            )
        )
        errors = np.zeros((size,))

        commutators: List[Operator] = []

        def build_j_coefficients(op_2: Operator) -> Tuple[np.ndarray, np.float64]:
            """Return the scalar products with ``[op_2, generator]`` and its leakage."""
            comm = commutator(op_2, generator).simplify()
            commutators.append(comm)
            error_sq = np.real(sp(comm, comm))
            hj = np.array([np.real(sp(op_1, comm)) for op_1 in operator_basis])
            # |Pi_{\parallel} A|^2 = h^*_{ji}g^{-1}_{ik} h_{kj}
            # = |L^{-1}_{ik} h_{kj}|^2
            proj_coeffs = l_inv @ hj
            # errors_j = |Pi_{\perp} [H,Q_j]| =
            # sqrt(|[H,Q_j]|^2- | L_{ki} h_{ij}|^2)
            norm_par = proj_coeffs @ proj_coeffs
            error_sq = (max(error_sq - norm_par, 0)) ** 0.5
            return hj, error_sq

        # This loop is parallelizable:
        for j, op_2 in enumerate(operator_basis):
            hij[:, j], errors[j] = build_j_coefficients(op_2)

        self._hij = hij
        self.gen_matrix = self.gram_inv @ hij
        self.errors = errors
        # [Q_j, G] for each element, reused by append_basis and leakage_gram.
        self._commutators = tuple(commutators)

    def coefficient_expansion(self, operator: Operator) -> NDArray:
        """Get the coefficients a_i s.t.

        the orthogonal projection of `operator` onto the basis is
        sum(a_i*b_i)

        Parameters
        ----------
        operator : Operator
            The operator to be decomposed on the basis elements.

        Returns
        -------
        NDArray
            the coefficients of the expansion.

        """
        sp = self.sp
        return self.gram_inv @ np.array(
            [sp(op, operator) for op in self.operator_basis]
        )

    def operator_norm(self, operator: Operator):
        """Compute the induced norm of operator."""
        return self.sp(operator, operator) ** 0.5

    def operator_from_coefficients(self, phi) -> Operator:
        """Build an operator from coefficients.

        Parameters
        ----------
        phi : array-like
            The coefficients of the expansion.

        Returns
        -------
        Operator
            The operator obtained from the components.

        """
        result = sum(op_i * a_i for op_i, a_i in zip(self.operator_basis, phi))
        assert result != 0
        return result

    def project_onto(self, operator) -> Operator:
        """Project operator onto the subspace.

        Parameters
        ----------
        operator : Operator
            The operator to be projected.

        Returns
        -------
        Operator
            The projection of the operator in the subspace spanned by
            the basis.

        """
        return self.operator_from_coefficients(self.coefficient_expansion(operator))

    def evolve(self, t: float, a_0: np.ndarray) -> Tuple[np.ndarray, float]:
        """Evolve the coefficients ``a_0`` of an operator expansion.

        Compute the coefficients for the expansion of the operator

        .. math::
            O(t) = \\sum_i a_i(t)\\, b_i

        evolving according to the projected evolution,
        given its expansion at :math:`t=0`, and the estimated error induced by
        the projection.

        Parameters
        ----------
        t : float
            Target time.
        a_0 : np.ndarray
            Initial coefficient vector.

        Returns
        -------
        tuple[np.ndarray, float]
            A pair ``(a_t, error)`` where ``a_t`` holds the evolved
            coefficients and ``error`` is the estimated projection error.

        """
        a_t = _linalg_expm(t * self.gen_matrix) @ a_0
        # The error is estimated by
        # |\Delta K| = |\int_0^t \sum_a \Pi_{\perp}[H,Q_a] phi_a(\tau)d \tau  |
        #            <= \sum_a |\Pi_{\perp}[H,Q_a]| |phi_a(t)| t
        #
        return a_t, t * self.errors @ np.abs(a_t)


class HierarchicalOperatorBasis(OperatorBasis):
    """
    Hierarchical Operator Basis.

    A HierarchicalOperatorBasis is a basis where the elements are linear
    combinations of iterated commutators of a seed element and the generator of
    the evolutions.
    """

    deep: int

    def __init__(
        self,
        seed: Operator,
        generator: Operator,
        deep: int = 1,
        sp: Optional[Callable] = None,
        n_body_projection: Callable = lambda x: x,
    ):
        if generator.isherm:
            generator = 1j * generator

        if sp is None:
            sp = fetch_hs_scalar_product()

        self.sp = sp
        self.generator = generator.simplify()
        self._build_basis(seed, deep, n_body_projection)
        self.build_tensors()

    def __add__(self, other):
        """Add two basis."""
        as_generic = OperatorBasis(
            self.operator_basis,
            self.generator,
            self.sp,
            precomputed_tensors={
                "gram": self.gram,
                "gram_inv": self.gram_inv,
                "errors": self.errors,
                "gen_matrix": self.gen_matrix,
                "hij": self._hij,
            },
        )
        # Keep the commutators computed while building the basis.
        commutators = getattr(self, "_commutators", None)
        if commutators is not None:
            as_generic._commutators = commutators
        return as_generic + other

    def _build_basis(
        self, seed: Operator, deep: int, projection_function: Optional[Callable] = None
    ):
        sp = self.sp
        seed = seed.simplify()
        seed_norm = np.abs(sp(seed, seed)) ** 0.5
        elements = [seed / seed_norm]
        norms = [seed_norm]
        dimension = deep + 1

        generator = self.generator
        errors = np.zeros((dimension,))
        closed = False
        tol_sq = QALMA_TOLERANCE**2
        commutators: List[Operator] = []
        for i in range(dimension):
            # commutator of the previous element
            new_elem = commutator(elements[-1], generator)
            if not new_elem.isherm:
                if isinstance(new_elem, SumOperator):
                    new_elem = SumOperator(
                        new_elem.terms, system=new_elem.system, isherm=True
                    )
                else:
                    new_elem = SumOperator(
                        (
                            new_elem,
                            new_elem.dag(),
                        ),
                        system=new_elem.system,
                        isherm=True,
                    )
                old_elem = new_elem
                assert (
                    old_elem.isherm
                ), f"old elem of type {type(new_elem)} should be herm"
                new_elem = new_elem.simplify()

            assert (
                new_elem.isherm
            ), f"hermiticity lost {type(old_elem)}->{type(new_elem)}"
            # [b_i, G] before the projection, stored for reuse.
            new_elem = new_elem.simplify()
            commutators.append(new_elem)
            # square norm of the commutator of the previous element
            comm_norm = np.abs(sp(new_elem, new_elem))
            # Initially, self.errors stores the squared norms of the
            # commutators.
            errors[i] = comm_norm
            # The new element is the projection of the commutator
            # of the previous element
            if projection_function is not None and comm_norm >= tol_sq:
                new_elem_proj = projection_function(new_elem)
                if new_elem_proj is not new_elem:
                    new_elem = new_elem_proj
                    comm_norm = np.abs(sp(new_elem, new_elem))

            if not new_elem.isherm:
                new_elem = new_elem.hermitian_part()

            new_elem = new_elem.tidyup()

            if not new_elem.isherm:
                new_elem = new_elem.hermitian_part()

            if np.abs(comm_norm) < tol_sq:
                closed = True
                deep = dimension = i + 1
                logger.warning(
                    """A commutator got (almost) zero norm.

                    deep->%d
                    """,
                    len(elements),
                )
                errors = errors[:dimension]
                break

            elem_norm = abs(comm_norm**0.5)
            new_elem = new_elem / elem_norm
            elements.append(new_elem)
            norms.append(elem_norm)

        self.errors = errors
        gram = gram_matrix(elements, sp)
        hij = np.zeros(
            (
                dimension,
                dimension,
            )
        )
        # One commutator per element of the basis, in the same order.
        self._commutators = tuple(commutators[: len(elements)])
        if closed:
            self.operator_basis = tuple(elements)
            self.gram = gram
            hij[:, : dimension - 1] = gram[:dimension, 1:]
            for j in range(dimension - 1):
                hij[:, j] *= norms[j + 1]
        else:
            self.operator_basis = tuple(elements[:dimension])
            self._commutators = tuple(commutators[:dimension])
            self.gram = gram[:dimension, :dimension]
            hij[:, :] = gram[:dimension, 1:]
            for j in range(dimension):
                hij[:, j] *= norms[j + 1]

        self._hij = hij

    def build_tensors(
        self, generator: Optional[Operator] = None, sp: Optional[Callable] = None
    ):
        """Build the tensors required to compute projections and evolutions.

        Parameters
        ----------
        generator : Optional[Operator], optional
            The generator of the time evolution. The default is None.
        sp : Optional[Callable], optional
            The scalar product. The default is None.

        Returns
        -------
        None

        """
        if generator is not None or sp is not None:
            logger.warning("A HierarchicalBasis cannot regenerate its elements.")

        # Loop to ensure that all the elements
        # in the basis are linearly independent.

        if not self.operator_basis:
            self.errors = np.array([])
            self.gram = self.gram_inv = self.gen_matrix = self._hij = np.array([])
            return

        while self.operator_basis:
            try:
                gram = self.gram
                l_gram = cholesky(gram)
                break
            except LinAlgError:
                logger.warning(
                    (
                        "using a non-independent set of operators. "
                        "Reduce it to a linearly independent set..."
                    )
                )
            # Remove the last element and try again
            seed = self.operator_basis[0]
            self.operator_basis = self.operator_basis[:-1]
            self.gram = gram[:-1, :-1]
            self._hij = self._hij[:-1, :-1]
            self.errors = self.errors[:-1]
            if not self.operator_basis:
                raise ValueError(
                    "The seed operator " f"{seed} seems to have zero norm."
                )

        hij = self._hij
        errors = self.errors

        l_inv = inv(l_gram)
        self.gram_inv = l_inv.T @ l_inv

        for j, row in enumerate(hij.T):
            proj_coeffs = l_inv @ row
            norm_par = proj_coeffs @ proj_coeffs
            errors[j] = (max(errors[j] - norm_par, 0)) ** 0.5

        self.errors = errors

        self.gen_matrix = self.gram_inv @ hij


def _cached_commutators(basis, generator) -> Optional[Tuple[Operator, ...]]:
    """Return the stored commutators ``[Q_j, generator]`` of ``basis``, if valid."""
    if not isinstance(basis, OperatorBasis) or generator is None:
        return None
    comms = getattr(basis, "_commutators", None)
    if comms is None or basis.generator is not generator:
        return None
    if len(comms) != len(basis.operator_basis):
        return None
    return comms


def append_basis(basis_1: OperatorBasis, basis_2: OperatorBasis | Iterable[Operator]):
    """
    Append basis.

    Build a new basis with the elements of basis_1 and the elements of
    basis_2, given preference to the elements in basis_1. Efficiently reuses
    precomputed tensors from basis_1.

    If basis_1 and basis_2 are the same objects, or basis_2 is generated
    by basis_1, then basis_1 is returned.
    """
    # If both basis are identical, return one of them.
    if basis_1 is basis_2 or not basis_2:
        return basis_1

    sp: Callable = basis_1.sp

    def rebuild_comm_norms(basis, hij):
        """Reconstruct the norm of the commutators from the stored arrays."""
        if basis.generator is None:
            return None
        norms = basis.errors**2
        norms = norms + np.array([hj @ gj for hj, gj in zip(hij.T, basis.gen_matrix.T)])
        return norms

    g11: NDArray
    g22: NDArray
    g11_inv: NDArray

    ops1 = basis_1.operator_basis
    basis_1_generator = basis_1.generator
    basis_1_hij = basis_1.gram @ basis_1.gen_matrix if basis_1_generator else None
    basis_1_comm_norms = rebuild_comm_norms(basis_1, basis_1_hij)
    if isinstance(basis_2, OperatorBasis):
        ops2 = basis_2.operator_basis
        basis_2_generator = basis_2.generator
        basis_2_gram = basis_2.gram
        basis_2_sp = basis_2.sp
        basis_2_hij = basis_2_gram @ basis_2.gen_matrix if basis_2_generator else None
        basis_2_comm_norms = rebuild_comm_norms(basis_2, basis_2_hij)
    else:
        ops2 = tuple(basis_2)
        basis_2_generator = None
        basis_2_gram = None
        basis_2_sp = None
        basis_2_hij = None
        basis_2_comm_norms = None

    same_sp: bool = sp is basis_2_sp
    generator = basis_1_generator or basis_2_generator
    operators = ops1 + ops2

    # --- Gram matrix blocks ---
    g11 = basis_1.gram  # (n1, n1)
    g11_inv = basis_1.gram_inv
    n2 = len(ops2)

    if same_sp:
        g22 = basis_2_gram if basis_2_gram is not None else gram_matrix(list(ops2), sp)
    else:
        g22 = gram_matrix(list(ops2), sp)
    if hasattr(sp, "compute_cross_gram_matrix"):
        g12 = sp.compute_cross_gram_matrix(ops1, ops2)
    else:
        g12 = do_compute_cross_gram_matrix(sp, ops1, ops2, dtype=g11.dtype)

    try:
        gram, gram_inv, g11, g22, li_indices = merge_gram_matrices(
            g11, g11_inv, g22, g12
        )
    except ValueError:
        logger.warning(
            (
                "basis_1 looks singular when combined with basis_2. "
                "Trying with full reconstruction"
            )
        )
        result = OperatorBasis(operators, generator, sp)
        return result

    n1, n2, n = len(g11), len(g22), len(gram)
    if n == n1:
        return basis_1

    if len(operators) != n:
        operators = tuple((operators[idx] for idx in li_indices))

    # Now, if generator is None, build the basis and return
    if generator is None:
        return OperatorBasis(
            operators,
            generator,
            sp,
            precomputed_tensors={
                "gram": gram,
                "gram_inv": gram_inv,
                "errors": np.zeros((n,)),
                "gen_matrix": np.zeros(
                    (
                        n,
                        n,
                    )
                ),
                "hij": np.zeros(
                    (
                        n,
                        n,
                    )
                ),
            },
        )

    # Build gen_matrix and errors

    def prepare_blocks(
        hij_block: Optional[NDArray],
        ops: Tuple[Operator, ...],
        gram_block: NDArray,
        errors: NDArray,
        n_block: int,
        reuse: bool,
        rows_it,
    ) -> Tuple[NDArray, NDArray, Tuple[Operator, ...]]:
        """Prepare the diagonal blocks."""
        if reuse and hij_block is not None:
            if n_block != len(hij_block):
                rows_li = tuple(rows_it)
                ops = tuple(ops[idx].hermitian_part() for idx in rows_li)
                assert all(op.isherm for op in ops), "must be hermitian"
                errors = np.array([errors[idx] for idx in rows_li])
                hij_block = cast(NDArray, hij_block)[rows_li, :][:, rows_li]

            return hij_block, errors, ops

        # If not reuse, just remove the ld operators from ops and return empty blocks.
        if n_block != len(ops):
            ops = tuple(ops[idx].hermitian_part() for idx in rows_it)

        return (
            np.empty(
                (
                    n_block,
                    n_block,
                ),
                dtype=g11.dtype,
            ),
            np.empty((n_block,), dtype=g11.dtype),
            ops,
        )

    def fill_h_blocks(b_1, b_2, h_diag, error_sq, reuse, comms_1, used):
        """Compute h12, err_1_sq and h11 if needed.

        ``comms_1`` holds the commutators of ``b_1`` when they are known; the
        commutators used are appended to ``used``.
        """
        hij_off = np.empty(
            (
                len(b_2),
                len(b_1),
            ),
            dtype=g11.dtype,
        )
        for j_idx, op_j in enumerate(b_1):
            if comms_1 is not None:
                comm = comms_1[j_idx]
            else:
                comm = commutator(op_j, generator).simplify()
            used.append(comm)
            # TODO: check if we gain something using
            # compute_cross_gram_matrix
            if not reuse:
                error_sq[j_idx] = sp(comm, comm)
                for i_idx, op_i in enumerate(b_1):
                    sp_val = sp(op_i, comm)
                    assert abs(np.imag(sp_val)) < 1e-10, f"{sp_val}"
                    h_diag[i_idx, j_idx] = np.real(sp_val)
            for i_idx, op_i in enumerate(b_2):
                sp_val = sp(op_i, comm)
                assert abs(np.imag(sp_val)) < 1e-10, f"{sp_val}"
                hij_off[i_idx, j_idx] = np.real(sp_val)
        return hij_off

    reuse_h11 = generator is basis_1_generator
    reuse_h22 = same_sp and generator is basis_2_generator

    n1_input = len(ops1)
    rows_1 = [idx for idx in li_indices if idx < n1_input]
    rows_2 = [idx - n1_input for idx in li_indices if idx >= n1_input]
    cached_1 = _cached_commutators(basis_1, generator)
    cached_2 = _cached_commutators(basis_2, generator)
    comms_1 = None if cached_1 is None else tuple(cached_1[idx] for idx in rows_1)
    comms_2 = None if cached_2 is None else tuple(cached_2[idx] for idx in rows_2)

    hij11, errors_1_sq, ops1 = prepare_blocks(
        basis_1_hij,
        ops1,
        g11,
        basis_1_comm_norms,
        n1,
        reuse_h11,
        (idx for idx in li_indices if idx < n1),
    )

    hij22, errors_2_sq, ops2 = prepare_blocks(
        basis_2_hij,
        ops2,
        g22,
        basis_2_comm_norms,
        n2,
        reuse_h22,
        (idx - n1 for idx in li_indices if idx >= n1),
    )
    operators = ops1 + ops2

    used_1: List[Operator] = []
    used_2: List[Operator] = []
    hij21 = fill_h_blocks(ops1, ops2, hij11, errors_1_sq, reuse_h11, comms_1, used_1)
    hij12 = fill_h_blocks(ops2, ops1, hij22, errors_2_sq, reuse_h22, comms_2, used_2)

    hij = np.block([[hij11, hij12], [hij21, hij22]])
    genij = gram_inv @ hij

    comms_norms_sq = np.block([errors_1_sq, errors_2_sq])
    errors = (
        np.array(
            [max(0, comms_norms_sq[i] - genij[:, i] @ hij[:, i]) for i in range(n)]
        )
        ** 0.5
    )
    result = OperatorBasis(
        operators,
        generator,
        sp,
        precomputed_tensors={
            "gram": gram,
            "gram_inv": gram_inv,
            "errors": errors,
            "gen_matrix": genij,
            "hij": hij,
        },
    )
    result._commutators = tuple(used_1 + used_2)
    return result


def prepend_basis(
    basis_1: OperatorBasis, basis_2: OperatorBasis | Iterable[Operator]
) -> OperatorBasis:
    """
    Prepend basis.

    Build a new basis with the elements of basis_1 and the elements of
    basis_2, given preference to the elements in basis_2.
    """
    # If the changes are trivial, return basis_1
    if basis_2 is basis_1 or not basis_2:
        return basis_1
    if not isinstance(basis_2, OperatorBasis):
        basis_2 = OperatorBasis(
            tuple(basis_2), generator=basis_1.generator, sp=basis_1.sp
        )

    # Append basis_1 to basis_2
    basis_2, basis_1 = basis_1, basis_2
    return append_basis(basis_1, basis_2)


def do_compute_cross_gram_matrix(sp, ops1, ops2, dtype=np.longdouble):
    """
    Compute cross Gram's matrix.

    Compute the cross elements of the Gram's matrix between operators ops1
    and ops2 regarding the scalar product `sp`.
    """
    g12 = np.empty(
        (
            len(ops1),
            len(ops2),
        ),
        dtype=dtype,
    )
    for i_idx, o1 in enumerate(ops1):
        for j_idx, o2 in enumerate(ops2):
            g12[i_idx, j_idx] = np.real(sp(o1, o2))
    return g12
