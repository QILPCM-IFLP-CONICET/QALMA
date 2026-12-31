r"""Lattice systems for the static path approximation (SPA) and SPA+RPA.

:class:`SPALattice` describes a Hamiltonian of the form

.. math::

    H = c + \sum_i h^0_i - \frac12\sum_{a,b} V_{ab}\,O_aO_b ,

where :math:`a=(i,\mu)` runs over the local operators :math:`O^\mu_i` (Hermitian
and acting on the site :math:`i`) and :math:`V` is a real symmetric matrix. It
is the form into which
:class:`~qalma.operators.quadratic.QuadraticFormOperator` decomposes any
operator with terms of one and two sites (:meth:`SPALattice.from_quadratic_form`).
A system of identical sites with the same coupling between all of them is a
particular case (:meth:`SPALattice.fully_connected`).

See :mod:`qalma.spa` for the formulas of the approximation.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from qalma.operators.arithmetic import OneBodyOperator
from qalma.operators.basic import LocalOperator
from qalma.operators.product import ScalarOperator
from qalma.operators.quadratic.build import build_quadratic_form_from_operator
from qalma.spa.integration import SPAIntegrator
from qalma.spa.results import SPASamples, _as_matrix, _sinhc

__all__ = ["SPALattice"]


def _site_matrix(operator: Any) -> np.ndarray:
    """Return the dense matrix of a local operator (qutip or array)."""
    matrix = operator.full() if hasattr(operator, "full") else operator
    return np.asarray(matrix, dtype=complex)


def _local_parts(operator: Any, index: Dict[Any, int], dims: List[int]):
    """Split a one-body operator into the matrices of each site and a constant."""
    factor = complex(getattr(operator, "prefactor", 1.0))
    parts = operator.terms if isinstance(operator, OneBodyOperator) else (operator,)
    local: Dict[int, np.ndarray] = {}
    scalar = 0.0
    for part in parts:
        if isinstance(part, ScalarOperator):
            scalar += (factor * complex(part.prefactor)).real
        elif isinstance(part, LocalOperator):
            i = index[part.site]
            matrix = factor * _site_matrix(part.operator)
            local[i] = local.get(i, 0) + matrix
        else:
            raise ValueError("Unsupported one-body term.")
    return local, scalar


@dataclass(frozen=True)
class _SiteGroup:
    """Sites with the same local dimension and number of operators, stacked."""

    #: Indices of the sites, ``(S,)``.
    sites: np.ndarray
    #: Local Hamiltonians ``(S, d, d)``.
    h0: np.ndarray
    #: Local operators ``(S, m, d, d)``.
    operators: np.ndarray
    #: Operators of the collective modes on each site ``(S, K, d, d)``.
    modes: np.ndarray
    #: Rows of the operators of each site in the reduced coupling matrix ``(S, m)``.
    rows: np.ndarray
    #: Number of sites of each class, ``(S,)``.
    multiplicity: np.ndarray


class SPALattice(SPAIntegrator):
    r"""Lattice system for the SPA and the SPA+RPA.

    The Hamiltonian is :math:`H=c+\sum_ih^0_i-\frac12\sum_{ab}V_{ab}O_aO_b`
    (see the module documentation).

    Parameters
    ----------
    h0 : sequence of array-like
        The local Hamiltonian of each site, ``(d_i, d_i)``.
    operators : sequence of sequence of array-like
        For each site, its Hermitian local operators :math:`O^\mu_i`. A site
        may have none.
    coupling : array-like
        The real symmetric matrix :math:`V`, indexed by the operators of all
        the sites in order.
    constant : float, default=0
        The constant :math:`c` of the Hamiltonian.
    tolerance : float, default=1e-10
        Eigenvalues of ``coupling`` below ``tolerance`` times the largest one
        are null: those modes have no static field.
    equivalent_sites : bool, default=True
        Compute once the sites that are equivalent, that is, that have the
        same local Hamiltonian and operators and the same rows of
        ``coupling``. It is exact (the RPA matrix is reduced to the sector of the
        vectors that are constant on each class; the others do not
        contribute), and the cost depends on the number of classes. It
        applies to the fully connected systems, whose sites are all
        equivalent, and to the systems with a few kinds of sites. With
        ``False`` every site is computed (the reference of the tests).

    Raises
    ------
    ValueError
        If the shapes are inconsistent, an operator is not Hermitian, or
        ``coupling`` is not real and symmetric.
    """

    def __init__(
        self,
        h0: Sequence[Any],
        operators: Sequence[Any],
        coupling: Any,
        constant: float = 0.0,
        tolerance: float = 1e-10,
        equivalent_sites: bool = True,
    ) -> None:
        self._equivalent_sites = equivalent_sites
        self.h0 = [_as_matrix(h) for h in h0]
        if len(operators) != len(self.h0):
            raise ValueError("There must be a list of operators for each site.")
        self.n_sites = len(self.h0)
        self.dims = [len(h) for h in self.h0]
        self.constant = float(constant)
        self.operators: List[np.ndarray] = []
        for dim, h_site, ops in zip(self.dims, self.h0, operators):
            matrices = np.array([_as_matrix(op) for op in ops]).reshape(-1, dim, dim)
            for matrix in (h_site, *matrices):
                if matrix.shape != (dim, dim) or not np.allclose(
                    matrix, matrix.conj().T, atol=1e-10
                ):
                    raise ValueError(
                        "The local operators must be square, Hermitian and of the "
                        "dimension of their site."
                    )
            self.operators.append(matrices)
        self.offsets = np.concatenate(
            [[0], np.cumsum([len(o) for o in self.operators])]
        )
        size = int(self.offsets[-1])
        coup = np.asarray(coupling, dtype=float).reshape(size, size)
        if not np.allclose(coup, coup.T):
            raise ValueError("`coupling` must be a real symmetric matrix.")
        self._tolerance = tolerance
        self._coupling = coup
        weights, vectors = np.linalg.eigh(coup)
        scale = max(np.abs(weights).max(initial=0.0), 1e-300)
        keep = np.abs(weights) > tolerance * scale
        order = np.array(
            sorted(
                (i for i in range(len(weights)) if keep[i]),
                key=lambda i: (weights[i] < 0, -abs(weights[i])),
            ),
            dtype=int,
        )
        #: Weights of the modes (the attractive ones first, in decreasing order).
        self.weights: np.ndarray = weights[order]
        #: Coefficients of the modes on the operators, ``(operators, modes)``.
        self.vectors: np.ndarray = vectors[:, order]
        #: For each site, the operators :math:`Q_{\nu,i}` of the modes.
        self.site_modes: List[np.ndarray] = [
            np.einsum(
                "mk,mij->kij",
                self.vectors[self.offsets[i] : self.offsets[i + 1]],
                self.operators[i],
            )
            for i in range(self.n_sites)
        ]
        self._norms = np.array(
            [[np.linalg.norm(mode, 2) for mode in modes] for modes in self.site_modes]
        ).reshape(self.n_sites, len(self.weights))
        self._groups = self._group_sites()

    @classmethod
    def from_operator(
        cls,
        hamiltonian: Any,
        tolerance: float = 1e-10,
        equivalent_sites: bool = True,
    ) -> "SPALattice":
        r"""Build the model of a :class:`qalma.operators.Operator` of one and two sites.

        The operator is decomposed with
        :func:`~qalma.operators.quadratic.build.build_quadratic_form_from_operator`
        and the result is passed to :meth:`from_quadratic_form`.

        Parameters
        ----------
        hamiltonian : Operator
            The Hermitian operator, with terms on one and two sites only.
        tolerance : float, default=1e-10
            See :class:`SPALattice`.
        equivalent_sites : bool, default=True
            See :class:`SPALattice`.

        Returns
        -------
        SPALattice

        Raises
        ------
        ValueError
            If the operator has terms on three or more sites, or is not
            Hermitian.
        """
        form = build_quadratic_form_from_operator(hamiltonian)
        return cls.from_quadratic_form(form, tolerance, equivalent_sites)

    @classmethod
    def from_quadratic_form(
        cls, form: Any, tolerance: float = 1e-10, equivalent_sites: bool = True
    ) -> "SPALattice":
        r"""Build the model of a :class:`~qalma.operators.quadratic.QuadraticFormOperator`.

        The form :math:`H=L+\sum_\alpha w_\alpha Q_\alpha^2` gives directly the
        collective operators of the Hubbard-Stratonovich transformation:
        :math:`Q_\alpha=\sum_iq_{\alpha i}` are sums of local operators and the
        interaction :math:`-\tfrac12 v_\alpha Q_\alpha^2` has :math:`v_\alpha=-2w_\alpha`,
        so the attractive modes are those with :math:`w_\alpha<0`. The local
        parts :math:`q_{\alpha i}` of each site are orthonormalized in the
        Hilbert-Schmidt metric to build the operators :math:`O_a` and the
        matrix :math:`V` of the model, which is then diagonalized again.
        The form must be complete: if it was truncated (``count`` of
        :func:`~qalma.operators.quadratic.build.build_quadratic_form_from_operator`)
        the model is that of the truncated Hamiltonian.

        Parameters
        ----------
        form : QuadraticFormOperator
            The Hermitian form, without remainder (``offset``) of three or
            more sites.
        tolerance : float, default=1e-10
            See :class:`SPALattice`.

        Returns
        -------
        SPALattice

        Raises
        ------
        ValueError
            If the form has a remainder or complex weights.
        """
        sites = list(form.system.dimensions)
        dims = [form.system.dimensions[site] for site in sites]
        index = {site: i for i, site in enumerate(sites)}
        offset = form.offset
        if offset is not None and not getattr(offset, "is_zero", False):
            raise ValueError("The operator has terms on three or more sites.")
        weights = np.asarray(form.weights)
        if np.abs(weights.imag).max(initial=0.0) > 1e-12:
            raise ValueError("The weights of the quadratic form must be real.")
        weights = weights.real
        h0 = [np.zeros((d, d), dtype=complex) for d in dims]
        constant = 0.0
        if form.linear_term is not None:
            local, constant = _local_parts(form.linear_term, index, dims)
            for i, matrix in local.items():
                h0[i] += matrix
        # q[alpha][i]: local part of each collective operator.
        modes = []
        for weight, operator in zip(weights, form.basis):
            local, scalar = _local_parts(operator, index, dims)
            # (Q'+c)^2 = Q'^2 + 2cQ' + c^2
            for i, matrix in local.items():
                h0[i] += 2 * weight * scalar * matrix
            constant += weight * scalar**2
            modes.append(local)
        operators: List[List[np.ndarray]] = []
        coefficients: List[np.ndarray] = []
        for i, dim in enumerate(dims):
            rows = [
                modes[a][i] if i in modes[a] else np.zeros((dim, dim), dtype=complex)
                for a in range(len(modes))
            ]
            coords = np.array(
                [np.concatenate([r.real.ravel(), r.imag.ravel()]) for r in rows]
            )
            coords = coords.reshape(len(modes), -1)
            if not coords.size or not np.any(coords):
                operators.append([])
                coefficients.append(np.zeros((len(modes), 0)))
                continue
            left, sing, right = np.linalg.svd(coords, full_matrices=False)
            keep = sing > tolerance * sing[0]
            basis = right[keep]
            operators.append(
                [
                    (b[: dim * dim] + 1j * b[dim * dim :]).reshape(dim, dim)
                    for b in basis
                ]
            )
            coefficients.append(coords @ basis.T)
        u_mat = np.concatenate(coefficients, axis=1)
        coupling = -2.0 * (u_mat.T * weights) @ u_mat
        return cls(h0, operators, coupling, constant, tolerance, equivalent_sites)

    # ------------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------------

    @classmethod
    def fully_connected(
        cls,
        h0: Any,
        operators: Sequence[Any],
        pair_coupling: Any,
        n_sites: int,
        tolerance: float = 1e-10,
        equivalent_sites: bool = True,
    ) -> "SPALattice":
        r"""Build ``n_sites`` identical sites that are coupled all with all.

        The Hamiltonian is
        :math:`H=\sum_ih^0-\frac{1}{2N}\sum_{i\neq j}\sum_{\mu\nu}J_{\mu\nu}
        O^\mu_iO^\nu_j`. The terms with :math:`i=j` are added and subtracted,
        :math:`\sum_{i\ne j}=\sum_{ij}-\sum_{i=j}`, so that the coupling
        between sites is the constant matrix :math:`V=J\otimes
        \mathbb{1}/N` (all its modes but the :math:`m` of :math:`J` vanish)
        and the local Hamiltonian is
        :math:`h^0+\frac{1}{2N}\sum_{\mu\nu}J_{\mu\nu}O^\mu O^\nu`.

        Parameters
        ----------
        h0 : array-like
            Local Hamiltonian, ``(d, d)``.
        operators : sequence of array-like
            The Hermitian local operators :math:`O^\mu`, each ``(d, d)``.
        pair_coupling : array-like
            The real symmetric matrix :math:`J`, ``(m, m)``.
        n_sites : int
            Number of sites :math:`N`.
        tolerance : float, default=1e-10
            See :class:`SPALattice`.

        Returns
        -------
        SPALattice

        Raises
        ------
        ValueError
            If ``n_sites`` is not positive or the shapes are inconsistent.
        """
        if n_sites < 1:
            raise ValueError("`n_sites` must be positive.")
        h0_matrix = _as_matrix(h0)
        ops = np.array([_as_matrix(op) for op in operators])
        coup = np.asarray(pair_coupling, dtype=float)
        if coup.shape != (len(ops), len(ops)) or not np.allclose(coup, coup.T):
            raise ValueError("`pair_coupling` must be a real symmetric (m, m) matrix.")
        local = sum(
            coup[m, n] * (ops[m] @ ops[n])
            for m, n in itertools.product(range(len(ops)), repeat=2)
        )
        full = np.kron(np.ones((n_sites, n_sites)) / n_sites, coup)
        return cls(
            [h0_matrix + local / (2 * n_sites)] * n_sites,
            [ops] * n_sites,
            full,
            0.0,
            tolerance,
            equivalent_sites,
        )

    def _width(self, beta: float, count: int) -> np.ndarray:
        """Return the width of the Gaussian of each of the first ``count`` fields."""
        return np.sqrt(self.weights[:count] / beta)

    def _reach(self, count: int) -> np.ndarray:
        """Return the largest value of the saddle point of each of the first fields."""
        return self.weights[:count] * self._norms[:, :count].sum(axis=0)

    def _rest_radius(self, first: int) -> np.ndarray:
        """Return the largest absolute average of the modes ``first:``."""
        return self._norms[:, first:].sum(axis=0)

    # ------------------------------------------------------------------
    # Local problems
    # ------------------------------------------------------------------

    def _site_classes(self) -> Dict[int, int]:
        """Return ``{representative: number of sites}`` of the equivalent sites.

        Two sites are equivalent if they have the same local Hamiltonian,
        operators and rows of the coupling matrix. Then the rows of the
        modes of the two sites are the same, and the coupling is constant on
        the class.
        """
        if not self._equivalent_sites:
            return {i: 1 for i in range(self.n_sites)}
        scale = max(np.abs(self._coupling).max(initial=0.0), 1e-300)
        classes: Dict[Any, int] = {}
        count: Dict[int, int] = {}
        for site in range(self.n_sites):
            rows = self._coupling[self.offsets[site] : self.offsets[site + 1]]
            key = tuple(
                (np.round(array / norm, 9) + 0.0).tobytes()
                for array, norm in (
                    (self.h0[site], max(np.abs(self.h0[site]).max(), 1e-300)),
                    (self.operators[site], 1.0),
                    (rows, scale),
                )
            ) + (self.dims[site],)
            representative = classes.setdefault(key, site)
            count[representative] = count.get(representative, 0) + 1
        return count

    def _group_sites(self) -> List[_SiteGroup]:
        """Stack the representatives of the classes with the same dimension.

        The hot loops work on all the classes of a group at once (arrays with a
        site axis), instead of a Python loop over the sites, and each class is
        computed once with the weight of its number of sites. The
        coupling is reduced to the rows of the representatives.
        """
        classes = self._site_classes()
        by_shape: Dict[Tuple[int, int], List[int]] = {}
        for site in classes:
            by_shape.setdefault(
                (self.dims[site], len(self.operators[site])), []
            ).append(site)
        groups = []
        kept_rows: List[np.ndarray] = []
        start = 0
        for sites in by_shape.values():
            original = np.stack(
                [np.arange(self.offsets[i], self.offsets[i + 1]) for i in sites]
            )
            kept_rows.append(original.reshape(-1))
            groups.append(
                _SiteGroup(
                    sites=np.array(sites),
                    h0=np.stack([self.h0[i] for i in sites]),
                    operators=np.stack([self.operators[i] for i in sites]),
                    modes=np.stack([self.site_modes[i] for i in sites]),
                    rows=start + np.arange(original.size).reshape(original.shape),
                    multiplicity=np.array([classes[i] for i in sites], dtype=float),
                )
            )
            start += original.size
        rows = np.concatenate(kept_rows) if kept_rows else np.zeros(0, dtype=int)
        self._reduced_coupling = self._coupling[np.ix_(rows, rows)]
        return groups

    def _local_problems(self, x: np.ndarray, beta: float):
        """Diagonalize the local Hamiltonians of every site for the fields ``x``.

        Returns, for each group of sites, ``(group, eps, vecs, pop, zloc)`` with
        the energies ``(G, S, d)``, the eigenvectors ``(G, S, d, d)``, the
        populations and the partition functions ``(G, S)`` of the ``S`` sites
        of the group at the ``G`` points.
        """
        problems = []
        for group in self._groups:
            if group.modes.shape[1]:
                local_h = group.h0[None] - np.einsum(
                    "gk,skij->gsij", x, group.modes, optimize=True
                )
            else:
                local_h = np.broadcast_to(group.h0, (len(x),) + group.h0.shape)
            eps, vecs = np.linalg.eigh(local_h)
            shifted = np.exp(-beta * (eps - eps[..., :1]))
            zloc = shifted.sum(axis=-1)
            problems.append((group, eps, vecs, shifted / zloc[..., None], zloc))
        return problems

    @staticmethod
    def _site_kubo(eps, vecs, pop, modes, beta: float):
        """Mean and Kubo-Mori covariance of the operators ``modes`` of each site.

        The arrays have a site axis: ``eps`` ``(G, S, d)``, ``vecs``
        ``(G, S, d, d)``, ``pop`` ``(G, S, d)``, ``modes`` ``(S, K, d, d)``.
        """
        local = np.einsum(
            "gsai,skab,gsbj->gskij", vecs.conj(), modes, vecs, optimize=True
        )
        mean = np.einsum("gskii,gsi->gsk", local, pop).real
        delta = beta * (eps[:, :, None, :] - eps[:, :, :, None])
        diff = pop[:, :, :, None] - pop[:, :, None, :]
        small = np.abs(delta) < 1e-9
        safe = np.where(small, 1.0, delta)
        weight = np.where(small, pop[:, :, :, None], diff / safe)
        cov = np.einsum(
            "gsakl,gsbkl,gskl->gsab", local, local.conj(), weight, optimize=True
        ).real
        return mean, cov

    def _rest_response(self, x_full, beta: float, first: int):
        r"""Return the mean and covariance of the collective modes ``first:``.

        :math:`\langle Q_\nu\rangle=\sum_i\langle Q_{\nu,i}\rangle` and the sum
        over the sites of the Kubo-Mori covariances.
        """
        total = len(self.weights)
        mean = np.zeros((len(x_full), total - first))
        cov = np.zeros((len(x_full), total - first, total - first))
        for group, eps, vecs, pop, _ in self._local_problems(x_full, beta):
            if not group.modes.shape[1]:
                continue
            site_mean, site_cov = self._site_kubo(
                eps, vecs, pop, group.modes[:, first:], beta
            )
            mult = group.multiplicity
            mean += np.einsum("gsk,s->gk", site_mean, mult)
            cov += np.einsum("gsab,s->gab", site_cov, mult) - np.einsum(
                "gsa,gsb,s->gab", site_mean, site_mean, mult, optimize=True
            )
        return mean, cov

    # ------------------------------------------------------------------
    # Weight of the static fields
    # ------------------------------------------------------------------

    def _log_rpa(self, problems, beta: float) -> Tuple[np.ndarray, np.ndarray]:
        r"""Return :math:`\ln C_\mathrm{RPA}` and the mask of points where it is valid."""
        n_points = len(problems[0][1])
        pieces = []
        n_total = 0
        for group, eps, vecs, pop, _ in problems:
            dim = eps.shape[-1]
            ia, ib = np.tril_indices(dim, k=-1)
            n_pairs = len(ia)
            n_ops = group.operators.shape[1]
            if not n_pairs or not n_ops:
                continue
            n_sites = len(group.sites)
            local = np.einsum(
                "gsai,smab,gsbj->gsmij",
                vecs.conj(),
                group.operators,
                vecs,
                optimize=True,
            )
            q_ext = np.concatenate(
                [local[..., ia, ib], local[..., ib, ia]], axis=-1
            )  # (G, S, m, 2P)
            q_minus = np.concatenate(
                [q_ext[..., n_pairs:], q_ext[..., :n_pairs]], axis=-1
            )
            lam = eps[..., ia] - eps[..., ib]
            lam = np.concatenate([lam, -lam], axis=-1)  # (G, S, 2P)
            pop_alpha = pop[..., ia] - pop[..., ib]
            pop_alpha = np.concatenate([pop_alpha, -pop_alpha], axis=-1)
            width = 2 * n_pairs
            columns = (
                n_total + np.arange(n_sites)[:, None] * width + np.arange(width)[None]
            )  # (S, 2P)
            pieces.append(
                (group.rows, columns, q_ext, q_minus, lam, pop_alpha)
                + (np.repeat(group.multiplicity, width),)
            )
            n_total += n_sites * width
        if not n_total:
            return np.zeros(n_points), np.ones(n_points, dtype=bool)
        size = len(self._reduced_coupling)
        q_all = np.zeros((n_points, size, n_total), dtype=complex)
        q_neg = np.zeros_like(q_all)
        lam_ext = np.empty((n_points, n_total))
        p_ext = np.empty((n_points, n_total))
        mult_ext = np.empty(n_total)
        for rows, columns, q_ext, q_minus, lam, pop_alpha, mult in pieces:
            mult_ext[columns.reshape(-1)] = mult
            index = (slice(None), rows[:, :, None], columns[:, None, :])
            q_all[index] = q_ext
            q_neg[index] = q_minus
            lam_ext[:, columns.reshape(-1)] = lam.reshape(n_points, -1)
            p_ext[:, columns.reshape(-1)] = pop_alpha.reshape(n_points, -1)
        coupling = np.einsum(
            "gas,ab,gbt->gst", q_neg, self._reduced_coupling, q_all, optimize=True
        )
        a_mat = p_ext[:, :, None] * coupling * mult_ext[None, None, :]
        idx = np.arange(n_total)
        a_mat[:, idx, idx] += lam_ext
        omegas = np.linalg.eigvals(a_mat)
        scale = np.maximum(np.abs(omegas).max(axis=1, keepdims=True), 1e-300)
        real_ok = np.abs(omegas.imag) <= 1e-7 * scale
        imag_ok = np.abs(omegas.real) <= 1e-7 * scale
        s_omega = _sinhc(beta * omegas / 2)
        valid = ((real_ok | imag_ok) & (s_omega.real > 0)).all(axis=1)
        s_lambda = _sinhc(beta * lam_ext / 2)
        log_c = 0.5 * (
            np.log(s_lambda).sum(axis=1)
            - np.log(np.where(s_omega.real > 0, s_omega.real, 1.0)).sum(axis=1)
        )
        return np.where(valid, log_c, 0.0), valid

    def _chunk_limit(self, chunk: int) -> int:
        """Bound the arrays of the RPA (about ``size**2`` per point) to ~0.5 GB."""
        size = len(self._reduced_coupling)
        return max(1, min(chunk, 16_000_000 // max(size * size, 1)))

    def log_weight(
        self, x: np.ndarray, beta: float, rpa: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        r"""Return the logarithm of the integrand of the CSPA (or of the SPA).

        Parameters
        ----------
        x : numpy.ndarray
            The integrated static fields, shape ``(G, k)`` (or ``(k,)``), the
            ``k`` attractive modes of largest weight. The others are at the
            saddle point.
        beta : float
            Inverse temperature.
        rpa : bool, default=True
            If False, the plain SPA integrand (no RPA factor).

        Returns
        -------
        log_w : numpy.ndarray
            :math:`\ln W(x)`, including the normalization of the Gaussian
            measure of the integrated fields and the Gaussian integral of the
            others.
        valid : numpy.ndarray of bool
            True where the RPA factor is valid and the saddle point of the
            other modes is a stable maximum.
        """
        x = np.atleast_2d(np.asarray(x, dtype=float))
        count = x.shape[1]
        if not min(1, self.n_fields) <= count <= self.n_fields:
            raise ValueError(
                f"The fields must have between {min(1, self.n_fields)} and "
                f"{self.n_fields} components."
            )
        extra = np.zeros(len(x))
        stable = np.ones(len(x), dtype=bool)
        if count < len(self.weights):
            x, extra, stable = self._solve_rest(x, beta)
        problems = self._local_problems(x, beta)
        log_w = (
            -beta * (x**2 / (2 * self.weights)).sum(axis=1)
            + 0.5 * np.log(beta / (2 * np.pi * self.weights[:count])).sum()
            - beta * self.constant
            + extra
        )
        for group, eps, _, _, zloc in problems:
            log_w = log_w + (np.log(zloc) - beta * eps[..., 0]) @ group.multiplicity
        if not rpa:
            return log_w, stable
        log_c, valid = self._log_rpa(problems, beta)
        return log_w + log_c, valid & stable

    # ------------------------------------------------------------------
    # Perturbations
    # ------------------------------------------------------------------

    def _perturbed(
        self,
        local: Optional[Dict[int, np.ndarray]] = None,
        coupling: Optional[np.ndarray] = None,
        constant: float = 0.0,
    ) -> "SPALattice":
        """Return the model with matrices added to h0 (by site), to V and to c."""
        h0 = [h.copy() for h in self.h0]
        for site, matrix in (local or {}).items():
            h0[site] = h0[site] + matrix
        pair = self._coupling if coupling is None else self._coupling + coupling
        return SPALattice(
            h0,
            self.operators,
            pair,
            self.constant + constant,
            self._tolerance,
            self._equivalent_sites,
        )

    def _decompose(self, site: int, matrix: np.ndarray) -> Tuple[float, np.ndarray]:
        """Write a local operator as ``a0 + sum c_mu O^mu`` and return ``(a0, c)``."""
        ops = self.operators[site]
        dim = self.dims[site]
        if matrix.shape != (dim, dim):
            raise ValueError(
                f"The operator is not in the span of the operators of the site {site}."
            )
        basis = np.concatenate([np.eye(dim)[None], ops], axis=0).reshape(
            len(ops) + 1, -1
        )
        coeffs, *_ = np.linalg.lstsq(basis.T, matrix.reshape(-1), rcond=None)
        if not np.allclose(basis.T @ coeffs, matrix.reshape(-1), atol=1e-9):
            raise ValueError(
                f"The operator is not in the span of the operators of the site {site}."
            )
        return float(coeffs[0].real), coeffs[1:].real

    def _sites(self, site: Optional[int]) -> List[int]:
        """Return the list of sites of an observable."""
        if site is None:
            return list(range(self.n_sites))
        if not 0 <= site < self.n_sites:
            raise ValueError(f"The site must be between 0 and {self.n_sites - 1}.")
        return [site]

    def expectation(
        self,
        operator: Any,
        beta: float,
        site: Optional[int] = None,
        delta: float = 1e-3,
        **options,
    ) -> float:
        r"""Return the average of a local operator, :math:`\langle A_i\rangle`.

        It is the derivative of :math:`\ln Z` with respect to a field that
        couples to :math:`A` on the site :math:`i`:
        :math:`\partial_t\ln Z=\beta\langle A_i\rangle` for
        :math:`h^0_i\to h^0_i-tA`. If ``site`` is None, the field acts on all
        the sites and the result is the average over them.

        Parameters
        ----------
        operator : array-like
            The Hermitian local operator :math:`A`, ``(d, d)`` (the same for
            all the sites if ``site`` is None).
        beta : float
            Inverse temperature.
        site : int, optional
            Index of the site (the order of ``h0``).
        delta : float, default=1e-3
            Step of the finite difference, in units of
            :math:`1/(\beta\|A\|)`.
        **options
            ``rpa``, ``points``, ``numfields``: see :meth:`log_partition`.

        Returns
        -------
        float
        """
        matrix = _as_matrix(operator)
        sites = self._sites(site)
        scale: float = max(float(np.linalg.norm(matrix, 2)), 1e-300)
        step: float = delta / (beta * scale)
        derivative = self._derivative(
            lambda t: self._perturbed(local={i: -t * matrix for i in sites}),
            beta,
            step,
            **options,
        )
        return derivative / (beta * len(sites))

    def sampled_expectation(
        self,
        samples: SPASamples,
        operator: Any,
        site: Optional[int] = None,
        delta: float = 1e-3,
    ) -> Tuple[float, float]:
        r"""Return :math:`\langle A_i\rangle` from the samples.

        The average is :math:`\partial_t\ln Z/\beta` for
        :math:`h^0_i\to h^0_i-tA` (per site if ``site`` is None, with the field
        on all the sites), that is, the mean over the samples of
        :math:`\partial_t\ln W(x;t)/\beta`. The derivative is taken at the same
        :math:`x` of each sample, so it has no statistical noise: it includes
        the contribution of the RPA factor and of the fields at the saddle
        point, and it is the same average as :meth:`expectation`.

        Parameters
        ----------
        samples : SPASamples
            Result of :meth:`sample`.
        operator : array-like
            The Hermitian local operator :math:`A`.
        site : int, optional
            Index of the site. If it is None, the average over the sites.
        delta : float, default=1e-3
            Relative step of the finite difference.

        Returns
        -------
        mean, error : float
            The estimate and its statistical error (from the spread between
            the chains).
        """
        self._check_samples(samples)
        matrix = _as_matrix(operator)
        sites = self._sites(site)
        step: float = delta / (
            samples.beta * max(float(np.linalg.norm(matrix, 2)), 1e-300)
        )
        chains, steps, count = samples.x.shape
        flat = samples.x.reshape(-1, count)
        up = self._perturbed(local={i: -step * matrix for i in sites}).log_weight(
            flat, samples.beta, rpa=samples.rpa
        )[0]
        down = self._perturbed(local={i: step * matrix for i in sites}).log_weight(
            flat, samples.beta, rpa=samples.rpa
        )[0]
        values = ((up - down) / (2 * step)).reshape(chains, steps)
        mean, error = self._chain_average(values)
        scale = samples.beta * len(sites)
        return mean / scale, error / scale

    def correlation(
        self,
        site_a: int,
        operator_a: Any,
        site_b: int,
        operator_b: Any,
        beta: float,
        delta: float = 1e-3,
        **options,
    ) -> float:
        r"""Return :math:`\langle A_iB_j\rangle` for two different sites.

        It is the derivative of :math:`\ln Z` with respect to the coupling
        :math:`-tA_iB_j` added to the Hamiltonian, for operators in the span
        of the operators of the model (and the identity) on their sites.

        Parameters
        ----------
        site_a, site_b : int
            Sites :math:`i\neq j`.
        operator_a, operator_b : array-like
            The Hermitian local operators.
        beta : float
            Inverse temperature.
        delta : float, default=1e-3
            Step of the finite difference.
        **options
            ``rpa``, ``points``, ``numfields``: see :meth:`log_partition`.

        Returns
        -------
        float

        Raises
        ------
        ValueError
            If the sites are equal or out of range, or an operator is not in
            the span of the operators of its site.
        """
        if site_a == site_b:
            raise ValueError("The two sites must be different.")
        self._sites(site_a)
        self._sites(site_b)
        a_0, a_vec = self._decompose(site_a, _as_matrix(operator_a))
        b_0, b_vec = self._decompose(site_b, _as_matrix(operator_b))
        size = int(self.offsets[-1])
        direction = np.zeros((size, size))
        rows = slice(self.offsets[site_a], self.offsets[site_a + 1])
        cols = slice(self.offsets[site_b], self.offsets[site_b + 1])
        # H -> H - t A B = H - t (a0 + a.O)(b0 + b.O)
        direction[rows, cols] = np.outer(a_vec, b_vec)
        direction[cols, rows] = np.outer(b_vec, a_vec)
        ops_a, ops_b = self.operators[site_a], self.operators[site_b]
        local_a = np.einsum("m,mij->ij", a_vec, ops_a)
        local_b = np.einsum("m,mij->ij", b_vec, ops_b)
        scale = max(np.abs(self._coupling).max(), 1e-300)
        step = delta * scale
        # The perturbation lifts null modes: they are not integrated.
        options.setdefault("numfields", self.n_fields)
        derivative = self._derivative(
            lambda t: self._perturbed(
                local={site_a: -t * b_0 * local_a, site_b: -t * a_0 * local_b},
                coupling=t * direction,
                constant=-t * a_0 * b_0,
            ),
            beta,
            step,
            **options,
        )
        # H -> H - t A B: d ln Z / dt = -beta <dH/dt> = beta <A B>.
        return derivative / beta

    # ------------------------------------------------------------------
    # Exact references
    # ------------------------------------------------------------------

    def _dense_hamiltonian(self):
        """Return the Hamiltonian (dense) and the function of the operator of a site."""
        dims = self.dims
        total_dim = int(np.prod(dims))

        def site(op, index):
            out = np.eye(1)
            for j, dim in enumerate(dims):
                out = np.kron(out, op if j == index else np.eye(dim))
            return out

        ham = self.constant * np.eye(total_dim, dtype=complex)
        for i, h_site in enumerate(self.h0):
            ham = ham + site(h_site, i)
        flat = [(i, op) for i, ops in enumerate(self.operators) for op in ops]
        full = [site(op, i) for i, op in flat]
        for a, b in itertools.product(range(len(full)), repeat=2):
            if self._coupling[a, b] != 0.0:
                ham = ham - 0.5 * self._coupling[a, b] * (full[a] @ full[b])
        return ham, site

    def _dense_state(self, beta: float):
        """Return the thermal density matrix, the Hamiltonian and the site function."""
        ham, site = self._dense_hamiltonian()
        energies, vectors = np.linalg.eigh(ham)
        boltz = np.exp(-beta * (energies - energies[0]))
        rho = (vectors * (boltz / boltz.sum())) @ vectors.conj().T
        return rho, ham, site

    def _check_size(self, max_dim: int) -> None:
        dimension = int(np.prod(self.dims))
        if dimension > max_dim:
            raise ValueError(
                f"The Hilbert space has dimension {dimension} > {max_dim}."
            )

    def exact_log_partition(self, beta: float, max_dim: int = 2**12) -> float:
        r"""Return the exact :math:`\ln Z` by diagonalizing :math:`H` (small systems).

        Parameters
        ----------
        beta : float
            Inverse temperature.
        max_dim : int, default=4096
            Largest Hilbert space dimension allowed.

        Returns
        -------
        float

        Raises
        ------
        ValueError
            If the dimension of the Hilbert space is larger than ``max_dim``.
        """
        self._check_size(max_dim)
        ham, _ = self._dense_hamiltonian()
        energies = np.linalg.eigvalsh(ham)
        shifted = -beta * (energies - energies[0])
        return float(-beta * energies[0] + np.log(np.exp(shifted).sum()))

    def exact_energy(self, beta: float, max_dim: int = 2**12) -> float:
        r"""Return the exact thermal energy (small systems).

        Parameters
        ----------
        beta : float
            Inverse temperature.
        max_dim : int, default=4096
            Largest Hilbert space dimension allowed.

        Returns
        -------
        float
        """
        self._check_size(max_dim)
        rho, ham, _ = self._dense_state(beta)
        return float(np.trace(rho @ ham).real)

    def exact_expectation(
        self, factors: Dict[int, Any], beta: float, max_dim: int = 2**12
    ) -> float:
        r"""Return the exact thermal average of a product operator (small systems).

        Parameters
        ----------
        factors : dict
            Maps the site to the local operator at that site.
        beta : float
            Inverse temperature.
        max_dim : int, default=4096
            Largest Hilbert space dimension allowed.

        Returns
        -------
        float
            The real part of :math:`\mathrm{tr}[\rho\prod_iA_i]`.
        """
        self._check_size(max_dim)
        rho, _, site = self._dense_state(beta)
        total = np.eye(int(np.prod(self.dims)), dtype=complex)
        for index, matrix in factors.items():
            total = total @ site(_as_matrix(matrix), index)
        return float(np.trace(rho @ total).real)
