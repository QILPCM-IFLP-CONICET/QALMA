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

import string
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from qalma.operators import (
    BlockOperator,
    LocalOperator,
    OneBodyOperator,
    Operator,
    ProductOperator,
    ScalarOperator,
    SumOperator,
)
from qalma.operators.quadratic import QuadraticFormOperator

__all__ = ["ProductStateKernel", "UnsupportedOperatorError"]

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
    """
    if type(op) is QuadraticFormOperator:
        _flatten(op.as_sum_of_products(), factor, acc)
    elif type(op) is SumOperator or type(op) is OneBodyOperator:
        factor = factor * complex(op.prefactor)
        for term in op.terms:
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
    elif type(op) is ProductOperator:
        names = list(op.site_factors)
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
            kernel cannot flatten (for instance Pauli sums or tensor
            products), or the generators are not one-body operators.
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
            kmat = 0.5 * (kmat + kmat.conj().swapaxes(-1, -2))
            evals, evecs = np.linalg.eigh(kmat)
            shifted = np.exp(-(evals - evals[:, :1]))
            norm = shifted.sum(axis=1, keepdims=True)
            pops = shifted / norm
            rho = (evecs * pops[:, None, :]) @ evecs.conj().swapaxes(-1, -2)
            # Tr[rho ln rho] = -sum_m p_m (e_m - e_min) - ln(norm)
            neg_entropy = -float(
                (pops * (evals - evals[:, :1])).sum() + np.log(norm).sum()
            )
            groups[dim] = _LocalState(kmat, evals, evecs, pops, rho, neg_entropy)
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

    def _responses(self, evaluation: _Evaluation) -> None:
        """Compute R, the mean-field operators h and the covariance G."""
        if evaluation.covariance is not None:
            return
        groups = evaluation.groups
        covariance = np.zeros((self.n_generators, self.n_generators))
        for dim, site_group in self._site_groups.items():
            state = groups[dim]
            evals, evecs, pops = (
                state.eigenvalues,
                state.eigenvectors,
                state.populations,
            )
            q_eig = evecs.conj().swapaxes(-1, -2) @ site_group.generators @ evecs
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
            state.response = evecs @ resp_eig @ evecs.conj().swapaxes(-1, -2)
            covariance += np.einsum(
                "anij,bnji->ab", site_group.generators, state.response
            ).real
            state.mean_field = np.zeros_like(state.rho)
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
                field_j = groups[block.dims[j]].mean_field
                assert field_j is not None
                np.add.at(field_j, block.positions[j], contracted)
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
