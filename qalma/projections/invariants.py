r"""
Bases of operators adapted to the symmetries of a state.

The state of a system whose Hamiltonian has a symmetry group :math:`G` is
invariant under :math:`G`. If the group acts as a product of local unitaries,
as the rotations of the spin or the spin flip do, the reduced state of a block
of sites is invariant under the action of the group on the block. A state
that is invariant is a function of the operators of the block that are
invariant too: the commutant of the group,

.. math::

    \mathcal{I}_G = \{X = X^\dagger :\ g(X) = X\ \ \forall g\in G\},

so the Max-Ent state of a block (see :mod:`qalma.tomography`) is the exponential
of a combination of operators of :math:`\mathcal{I}_G`, and it is fixed
by their expectation values. The symmetry reduces the number of operators
that must be measured: for a spin :math:`1/2` the only invariant operator of
a site under the rotations about :math:`z` is :math:`S^z`, and there is none
under the rotations about any axis.

The functions of this module build an orthonormal basis of
:math:`\mathcal{I}_G` for a block of sites:

:func:`invariant_operator_basis`
    The basis, for the symmetries given by additive charges (as
    :math:`S^z_\text{tot}`, a :math:`U(1)` symmetry; all the components of
    the total spin give :math:`SU(2)`), parities (as the spin flip, see
    :func:`~qalma.projections.symmetries.project_parity_like`) and
    time reversal (as in
    :func:`~qalma.projections.symmetries.project_time_reversal`).

:func:`conserved_charges`
    Which of the candidate charges commute with an operator, for instance with
    the generator of a Gibbs state.

Examples
--------
>>> from qalma.model import build_system
>>> from qalma.projections.invariants import invariant_operator_basis
>>> system = build_system("chain lattice", "spin", L=2, J=1)
>>> sites = sorted(system.sites)
>>> len(invariant_operator_basis(system, sites[:1], charges=("Sz",)))
1
>>> len(invariant_operator_basis(system, sites[:1], charges=("Sx", "Sy", "Sz")))
0
>>> len(invariant_operator_basis(system, sites, charges=("Sz",)))
5
>>> len(invariant_operator_basis(system, sites, charges=("Sx", "Sy", "Sz")))
1
"""

from itertools import combinations, product
from math import sqrt
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import qutip
from numpy.typing import NDArray

from qalma import settings
from qalma.operators.basic import Operator
from qalma.operators.block import BlockOperator

__all__ = ["conserved_charges", "invariant_operator_basis"]

#: Singular values below this fraction of the largest one are zero when the
#: operators that commute with the symmetries are found.
_SYMMETRY_RTOL = 1.0e-10

#: A candidate with a norm smaller than this after the projection and the
#: orthogonalization is linearly dependent of the operators already accepted.
_DEPENDENCE_TOLERANCE = 1.0e-7


# ----------------------------------------------------------------------
# Detection of the conserved charges
# ----------------------------------------------------------------------


def _site_operator_or_none(system, name: str, site: str):
    """The local operator ``name`` of a site, or ``None`` if there is not."""
    try:
        return system.site_operator(name, site)
    except (KeyError, ValueError, TypeError):
        return None


def conserved_charges(
    generator: Operator,
    candidates: Sequence[str] = ("Sx", "Sy", "Sz"),
) -> Tuple[str, ...]:
    """Find the candidate charges that commute with an operator.

    The charge of a name ``"Sz"`` is the sum of the local operators with that
    name over all the sites of the system.

    Parameters
    ----------
    generator : Operator
        Operator that is tested, for instance the generator ``k`` of a
        Gibbs state, or the Hamiltonian. A state with a generator
        (``state.k``) is accepted too.
    candidates : sequence of str, optional
        Names of local operators. The default are the components of the spin.
        The names that are not local operators of the system are skipped.

    Returns
    -------
    tuple of str
        The names of the candidates whose charge commutes with ``generator``,
        in the order of ``candidates``. Pass it as ``charges`` to
        :func:`invariant_operator_basis`.

    Notes
    -----
    The commutator is computed symbolically, and it must vanish exactly after
    simplification. Couplings that are equal only up to rounding errors can
    hide a symmetry.
    """
    generator = getattr(generator, "k", generator)
    system = generator.system
    sites = list(system.sites)
    found: List[str] = []
    for name in candidates:
        terms = [_site_operator_or_none(system, name, site) for site in sites]
        if not terms or any(term is None for term in terms):
            continue
        charge = terms[0]
        for term in terms[1:]:
            charge = charge + term
        commutator = (generator * charge - charge * generator).simplify()
        if not bool(commutator):
            found.append(name)
    return tuple(found)


# ----------------------------------------------------------------------
# Linear algebra on the space of hermitian matrices
# ----------------------------------------------------------------------


def _hermitian_units(dim: int) -> NDArray:
    """Orthonormal basis of the hermitian matrices of dimension ``dim``.

    The result has shape ``(dim**2, dim, dim)``, and it is orthonormal for
    ``Tr(x y)``. The matrices are the ``dim`` projectors, and the
    symmetric and antisymmetric combinations of the off-diagonal units.
    """
    units = np.zeros((dim * dim, dim, dim), dtype=complex)
    for i in range(dim):
        units[i, i, i] = 1.0
    index = dim
    root = 1.0 / sqrt(2.0)
    for i in range(dim):
        for j in range(i + 1, dim):
            units[index, i, j] = root
            units[index, j, i] = root
            units[index + 1, i, j] = 1j * root
            units[index + 1, j, i] = -1j * root
            index += 2
    return units


def _coordinates(units: NDArray, matrices: NDArray) -> NDArray:
    """Coordinates ``Tr(units[k] matrix)`` of hermitian matrices (real)."""
    count = units.shape[0]
    flat_units = units.reshape(count, -1)
    flat_matrices = np.swapaxes(matrices, -1, -2).reshape(-1, count)
    return (flat_units @ flat_matrices.T).real


def _from_coordinates(units: NDArray, coords: NDArray) -> NDArray:
    """The hermitian matrix with the given coordinates."""
    return np.tensordot(coords, units, axes=(0, 0))


def _constraint_matrices(
    units: NDArray,
    charges: Sequence[NDArray],
    unitaries: Sequence[NDArray],
    conjugate: bool,
) -> List[NDArray]:
    """Matrices whose joint kernel are the coordinates of the invariants."""
    count = units.shape[0]
    rows: List[NDArray] = []
    for charge in charges:
        # i [Q, E] is hermitian if E is
        image = 1j * (charge @ units - units @ charge)
        rows.append(_coordinates(units, image))
    identity = np.eye(count)
    for unitary in unitaries:
        image = unitary @ units @ unitary.conj().T
        rows.append(_coordinates(units, image) - identity)
    if conjugate:
        rows.append(_coordinates(units, units.conj()) - identity)
    return rows


def _invariant_subspace(constraints: Sequence[NDArray], count: int) -> NDArray:
    """Orthonormal columns that span the joint kernel of the constraints."""
    if not constraints:
        return np.eye(count)
    stacked = np.vstack(constraints)
    triangular = np.linalg.qr(stacked, mode="r")
    _, values, vh = np.linalg.svd(triangular, full_matrices=True)
    scale = max(1.0, float(values.max(initial=0.0)))
    rank = int(np.count_nonzero(values > _SYMMETRY_RTOL * scale))
    return vh[rank:].T.copy()


# ----------------------------------------------------------------------
# Local operators, ordered by degree
# ----------------------------------------------------------------------


def _append_orthonormal(basis: List[NDArray], matrix: NDArray) -> bool:
    """Add the traceless hermitian part of ``matrix`` to an orthonormal list."""
    dim = matrix.shape[0]
    matrix = matrix - np.trace(matrix) / dim * np.eye(dim)
    for _ in range(2):
        for element in basis:
            matrix = matrix - np.trace(element @ matrix).real * element
    norm = sqrt(max(np.trace(matrix @ matrix).real, 0.0))
    if norm < _DEPENDENCE_TOLERANCE:
        return False
    basis.append(matrix / norm)
    return True


def _hermitian_parts(matrix: NDArray) -> Tuple[NDArray, NDArray]:
    dagger = matrix.conj().T
    return (matrix + dagger) / 2, 1j * (matrix - dagger) / 2


def _local_basis(system, site: str) -> List[NDArray]:
    """Orthonormal, traceless, hermitian operators of a site, low degree first.

    They are built from the operators of the site that the system defines
    (for a spin, the components of the spin), then from their products, until
    they span all the operators of the site. The first ones are the
    generators, for instance ``Sx``, ``Sy`` and ``Sz`` of a spin.
    """
    dim = system.dimensions[site]
    generators: List[NDArray] = []
    for name in system.sites[site]["operators"]:
        if name == "identity":
            continue
        matrix = system.site_operator(name, site).to_qutip((site,)).full()
        generators.extend(_hermitian_parts(matrix))
    basis: List[NDArray] = []
    pool: List[NDArray] = []
    for matrix in generators:
        if _append_orthonormal(basis, matrix):
            pool.append(basis[-1])
    target = dim * dim - 1
    level = list(basis)
    while len(basis) < target and level:
        new_level: List[NDArray] = []
        for left in pool:
            for right in level:
                product_matrix = left @ right
                for part in _hermitian_parts(product_matrix):
                    if len(basis) < target and _append_orthonormal(basis, part):
                        new_level.append(basis[-1])
        level = new_level
    if len(basis) < target:
        # The operators of the site do not generate all of them: complete.
        for unit in _hermitian_units(dim):
            if len(basis) < target:
                _append_orthonormal(basis, unit)
    return basis


# ----------------------------------------------------------------------
# The basis
# ----------------------------------------------------------------------


def invariant_operator_basis(
    system,
    sites: Sequence[str],
    *,
    charges: Sequence[str] = (),
    parities: Sequence[str] = (),
    time_reversal: bool = False,
    max_support: Optional[int] = None,
    max_dimension: Optional[int] = None,
) -> List[BlockOperator]:
    r"""Build an orthonormal basis of the operators of a block that are invariant.

    The operators are hermitian, traceless, orthonormal for the
    Hilbert-Schmidt scalar product :math:`\mathrm{Tr}(X^\dagger Y)`, and
    commute with the action of the symmetries on the block: the sum of the
    charge over the sites of the block, the product of the parity operator,
    and the complex conjugation if ``time_reversal`` is set. The identity is
    not included: it is invariant always, and its coefficient is the
    normalization of a state.

    They are ordered by their support: first the operators of one site, then
    of two sites, and so on. In each group the operators are linear
    combinations of the products of the local operators of the sites (for a
    spin, ``Sx``, ``Sy``, ``Sz`` and their products) that come first in
    the order of the sites. The symmetry acts independently on every site, so
    the invariant combination of operators of a set of sites acts on that
    set only.

    Parameters
    ----------
    system : SystemDescriptor
        The system.
    sites : sequence of str
        Names of the sites of the block.
    charges : sequence of str, optional
        Names of local operators. The charge is the sum of them over the
        sites of the block, and the operators commute with it. For the
        :math:`U(1)` symmetry about the axis :math:`z` use ``("Sz",)``, and
        ``("Sx", "Sy", "Sz")`` for :math:`SU(2)`.
    parities : sequence of str, optional
        Names of local operators with eigenvalues :math:`\pm 1`. The product
        of the operator over the sites of the block is a unitary, and the
        invariant operators are not changed by the conjugation with it (see
        :func:`~qalma.projections.symmetries.project_parity_like`).
    time_reversal : bool, optional
        If true, the invariant operators are real matrices in the product
        basis of the sites, as the states projected with
        :func:`~qalma.projections.symmetries.project_time_reversal`.
    max_support : int, optional
        If given, only the operators that act on ``max_support`` sites or
        fewer are built. The result is then not a basis of all the invariant
        operators. By default, all of them.
    max_dimension : int, optional
        Largest dimension of the Hilbert space of the block. The default is
        ``qalma.settings.MAXIMUM_INVARIANT_BLOCK_DIMENSION``.

    Returns
    -------
    list of BlockOperator
        The operators. If no symmetry is given, a basis of all the
        hermitian traceless operators of the block.

    Raises
    ------
    ValueError
        If a site is not in the system, if the block is larger than
        ``max_dimension``, or if the name of a symmetry is not a local
        operator of the sites of the block.

    Notes
    -----
    The invariant operators are the null space of the linear maps
    :math:`X\mapsto i[Q,X]`, :math:`X\mapsto UXU^\dagger-X` and
    :math:`X\mapsto \bar X - X`, on the real space of the hermitian matrices of
    the block. It is computed with dense matrices, and the cost grows as the
    sixth power of the dimension of the block.
    """
    sites = tuple(sites)
    if not sites:
        raise ValueError("the block has no sites.")
    if len(set(sites)) != len(sites):
        raise ValueError(f"repeated sites in {sites}.")
    unknown = [site for site in sites if site not in system.sites]
    if unknown:
        raise ValueError(f"sites {unknown} are not in the system.")
    dims = [int(system.dimensions[site]) for site in sites]
    total = int(np.prod(dims))
    limit = (
        settings.MAXIMUM_INVARIANT_BLOCK_DIMENSION
        if max_dimension is None
        else max_dimension
    )
    if total > limit:
        raise ValueError(
            f"the Hilbert space of the block has dimension {total}, larger "
            f"than the maximum {limit}."
        )

    def local_matrices(name: str) -> List[NDArray]:
        matrices = []
        for site in sites:
            operator = _site_operator_or_none(system, name, site)
            if operator is None:
                raise ValueError(
                    f"{name!r} is not a local operator of the site {site!r}."
                )
            matrices.append(operator.to_qutip(sites).full())
        return matrices

    def block_sum(name: str) -> NDArray:
        terms = local_matrices(name)
        return sum(terms[1:], terms[0])

    def block_product(name: str) -> NDArray:
        matrix = np.eye(total, dtype=complex)
        for local in local_matrices(name):
            matrix = matrix @ local
        return matrix

    units = _hermitian_units(total)
    count = units.shape[0]
    constraints = _constraint_matrices(
        units,
        [block_sum(name) for name in charges],
        [block_product(name) for name in parities],
        time_reversal,
    )
    invariant = _invariant_subspace(constraints, count)

    # Remove the identity: it is invariant, and has no information.
    identity = _coordinates(units, np.eye(total, dtype=complex)[None])[:, 0]
    identity = identity / np.linalg.norm(identity)
    projector = invariant @ invariant.T - np.outer(identity, identity)
    target = invariant.shape[1] - 1

    accepted = np.zeros((count, 0))
    local = {site: _local_basis(system, site) for site in sites}
    max_degree = len(sites) if max_support is None else min(max_support, len(sites))

    def candidates():
        for degree in range(1, max_degree + 1):
            for subset in combinations(range(len(sites)), degree):
                choices = [range(len(local[sites[pos]])) for pos in subset]
                for indices in product(*choices):
                    factors = [np.eye(dim) for dim in dims]
                    for pos, index in zip(subset, indices):
                        factors[pos] = local[sites[pos]][index]
                    matrix = factors[0]
                    for factor in factors[1:]:
                        matrix = np.kron(matrix, factor)
                    yield matrix

    for matrix in candidates():
        if accepted.shape[1] >= target:
            break
        vector = projector @ _coordinates(units, matrix[None])[:, 0]
        for _ in range(2):
            vector = vector - accepted @ (accepted.T @ vector)
        norm = np.linalg.norm(vector)
        if norm > _DEPENDENCE_TOLERANCE:
            accepted = np.column_stack([accepted, vector / norm])

    if max_support is None and accepted.shape[1] < target:
        # The products of local operators did not reach every direction
        # (a rank deficiency of the candidates): complete from the projector.
        residual = projector - accepted @ accepted.T
        values, vectors = np.linalg.eigh((residual + residual.T) / 2)
        extra = vectors[:, values > 0.5]
        accepted = np.column_stack([accepted, extra])

    qutip_dims = [dims, dims]
    names: Dict[str, int] = {site: pos for pos, site in enumerate(sites)}
    result: List[BlockOperator] = []
    for column in accepted.T:
        matrix = _from_coordinates(units, column)
        result.append(
            BlockOperator(qutip.Qobj(matrix, dims=qutip_dims), system, names=names)
        )
    return result
