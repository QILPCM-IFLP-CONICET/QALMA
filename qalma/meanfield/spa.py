r"""Static path approximation (SPA) and SPA+RPA for fully connected systems.

Consider :math:`N` identical sites with the Hamiltonian

.. math::

    H = \sum_i h^0_i - \frac{1}{2N} \sum_{i,j} \sum_{\mu\nu}
        V_{\mu\nu}\, O^\mu_i O^\nu_j ,

where :math:`h^0` and :math:`O^\mu` are local operators (the terms with
:math:`i=j` are part of the sum). Diagonalizing :math:`V=\sum_\nu v_\nu u_\nu
u_\nu^T` and defining :math:`Q_\nu=\sum_\mu u_{\mu\nu}O^\mu`, the interaction
is a sum of squares of collective operators,
:math:`-\tfrac{1}{2N}\sum_\nu v_\nu (\sum_i Q_{\nu i})^2`. The
Hubbard-Stratonovich transformation writes the partition function as a path
integral over fields :math:`x_\nu(\tau)` (see :cite:t:`Canosa2010SPA` and
:cite:t:`MateraThesis`). In the *static path approximation* only the static
component :math:`x_\nu` (the time average of the path) is integrated,

.. math::

    Z_\mathrm{SPA} = \int \prod_\nu \sqrt{\frac{N\beta}{2\pi v_\nu}}\,dx_\nu\;
    e^{-N\beta\sum_\nu x_\nu^2/2v_\nu}\;
    \left[\mathrm{tr}\, e^{-\beta h(x)}\right]^N ,
    \qquad h(x)=h^0-\sum_\nu x_\nu Q_\nu ,

and in the SPA+RPA (CSPA) the fluctuations of the non-static components are
included in the random-phase approximation for each :math:`x`, which
multiplies the integrand by

.. math::

    C_\mathrm{RPA}(x)=\prod_{\alpha>0}
    \frac{\omega_\alpha \sinh(\beta\lambda_\alpha/2)}
         {\lambda_\alpha \sinh(\beta\omega_\alpha/2)} .

Here :math:`\lambda_\alpha=\varepsilon_k-\varepsilon_l` are the transitions of
:math:`h(x)` and :math:`\pm\omega_\alpha` the eigenvalues of

.. math::

    A_{\alpha\alpha'}=\lambda_\alpha\delta_{\alpha\alpha'}
    + p_\alpha\sum_\nu v_\nu\, Q^\nu_{-\alpha}Q^\nu_{\alpha'},

with :math:`p_\alpha=p_k-p_l` the difference of the populations of the levels
of the transition :math:`\alpha=(k,l)` and :math:`Q^\nu_\alpha=\langle
k|Q_\nu|l\rangle`. Because the coupling is the same for every pair of sites,
only the collective problem of a single site is needed, and the cost does not
depend on :math:`N`. For spin 1/2 with three attractive modes these
expressions are Eqs. (5.17)-(5.22) of :cite:t:`MateraThesis`.

The RPA factor is real while the :math:`\omega_\alpha` are real or purely
imaginary with :math:`\beta|\omega_\alpha|<2\pi`, that is, until
:math:`\omega_\alpha^2+\omega_1^2` vanishes for the first Matsubara frequency
:math:`\omega_1=2\pi/\beta`. Beyond that point the CSPA breaks down: the
functions of this module warn (:class:`SPABreakdownWarning`) and use the
saddle point of the static integral (the mean field plus the RPA, as in
:cite:t:`Canosa2010SPA`).

Only the modes with :math:`v_\nu>0` (attractive) have a static field. Up to
three fields are integrated on a grid; if there are more attractive modes, or
to reduce the cost, ``numfields`` integrates the modes of largest weight and
leaves the static fields of the others at the saddle point of the integral for
each value of the integrated ones (the mean field of the rest, with its
Gaussian fluctuations). The modes with :math:`v_\nu<0` are not supported yet.
"""

from __future__ import annotations

import itertools
import math
import warnings
from dataclasses import dataclass
from typing import Any, Optional, Sequence, Tuple

import numpy as np
from scipy import optimize

__all__ = ["SPABreakdownWarning", "SPAResult", "UniformSPAModel"]

#: Largest number of integrated static fields on a grid.
MAX_GRID_FIELDS = 3

#: Number of maxima of the static integral that the saddle point refines.
MAX_SADDLE_CANDIDATES = 6

#: Fraction of the weight of the SPA integrand in the points where the RPA
#: breaks down above which the saddle point is used instead.
BREAKDOWN_TOLERANCE = 1e-3


class SPABreakdownWarning(UserWarning):
    """The RPA of the SPA+RPA breaks down in a relevant region of the integral."""


@dataclass
class SPAResult:
    r"""Result of a SPA or SPA+RPA calculation.

    Attributes
    ----------
    log_z : float
        :math:`\ln Z`.
    method : str
        ``"spa"``, ``"cspa"`` (SPA+RPA by quadrature) or ``"saddle"``
        (saddle point plus RPA).
    breakdown_weight : float
        Fraction of the weight of the integrand of the SPA that is in points
        where the RPA breaks down (0 if the RPA was not used).
    n_points : int
        Number of points of the quadrature (0 for the saddle point).
    """

    log_z: float
    method: str
    breakdown_weight: float = 0.0
    n_points: int = 0


def _as_matrix(op: Any) -> np.ndarray:
    """Return a numpy array from an array-like or a Qobj-like object."""
    if hasattr(op, "full"):
        op = op.full()
    return np.asarray(op, dtype=complex)


def _sinhc(z: np.ndarray) -> np.ndarray:
    """Return sinh(z)/z, equal to 1 at z=0."""
    small = np.abs(z) < 1e-8
    safe = np.where(small, 1.0, z)
    return np.where(small, 1.0 + z**2 / 6, np.sinh(safe) / safe)


class UniformSPAModel:
    r"""Fully connected system of identical sites, for the SPA and the SPA+RPA.

    The Hamiltonian is
    :math:`H=\sum_i h^0_i-\frac{1}{2N}\sum_{ij}\sum_{\mu\nu}V_{\mu\nu}
    O^\mu_iO^\nu_j`, see the module documentation.

    Parameters
    ----------
    h0 : array-like
        Local Hamiltonian, shape ``(d, d)``.
    operators : sequence of array-like
        The Hermitian local operators :math:`O^\mu`, each ``(d, d)``.
    coupling : array-like
        The real symmetric matrix :math:`V`, ``(m, m)``. It must have no
        negative eigenvalues (see :meth:`from_pair_couplings` for the usual
        form of the Hamiltonian).
    n_sites : int
        Number of sites :math:`N`.
    tolerance : float, default=1e-10
        Eigenvalues of ``coupling`` below ``tolerance`` times the largest one
        are null: those modes are not integrated (their static integral is a
        delta at zero).

    Raises
    ------
    ValueError
        If the shapes are inconsistent, an operator is not Hermitian, or
        ``coupling`` has a negative eigenvalue (a repulsive mode).
    """

    def __init__(
        self,
        h0: Any,
        operators: Sequence[Any],
        coupling: Any,
        n_sites: int,
        tolerance: float = 1e-10,
    ) -> None:
        self.h0 = _as_matrix(h0)
        dim = self.h0.shape[0]
        ops = np.array([_as_matrix(op) for op in operators])
        if self.h0.shape != (dim, dim) or ops.shape[1:] != (dim, dim):
            raise ValueError("The local operators must be square and of the same size.")
        for matrix in (self.h0, *ops):
            if not np.allclose(matrix, matrix.conj().T, atol=1e-10):
                raise ValueError("The local operators must be Hermitian.")
        coup = np.asarray(coupling, dtype=float)
        if coup.shape != (len(ops), len(ops)) or not np.allclose(coup, coup.T):
            raise ValueError("`coupling` must be a real symmetric (m, m) matrix.")
        if n_sites < 1:
            raise ValueError("`n_sites` must be positive.")
        weights, vectors = np.linalg.eigh(coup)
        scale = max(np.abs(weights).max(), 1e-300)
        if weights.min() < -tolerance * scale:
            raise ValueError(
                "The coupling has repulsive modes (negative eigenvalues), "
                "which are not supported yet."
            )
        order = np.argsort(-weights)
        weights, vectors = weights[order], vectors[:, order]
        keep = weights > tolerance * scale
        self.dim = dim
        self.n_sites = int(n_sites)
        #: Weights :math:`v_\nu>0` of the modes, in decreasing order.
        self.weights: np.ndarray = weights[keep]
        #: The collective operators :math:`Q_\nu` (local part), ``(m, d, d)``.
        self.modes: np.ndarray = np.einsum("mk,mij->kij", vectors[:, keep], ops)

    @classmethod
    def from_pair_couplings(
        cls,
        h0: Any,
        operators: Sequence[Any],
        pair_coupling: Any,
        n_sites: int,
        tolerance: float = 1e-10,
    ) -> "UniformSPAModel":
        r"""Build the model of :math:`H=\sum_i h^0_i-\frac{1}{2N}\sum_{i\neq j}J_{\mu\nu}O^\mu_iO^\nu_j`.

        The terms with :math:`i=j` are added and subtracted:
        :math:`\sum_{i\ne j}=\sum_{ij}-\sum_{i=j}`, so that the coupling is
        :math:`V=J` and the local Hamiltonian is
        :math:`h^0+\frac{1}{2N}\sum_{\mu\nu}J_{\mu\nu}O^\mu O^\nu`. Adding
        the diagonal makes the matrix of couplings between sites constant,
        so that all its modes but one vanish.

        Parameters
        ----------
        h0, operators, n_sites, tolerance
            See :class:`UniformSPAModel`.
        pair_coupling : array-like
            The matrix :math:`J` of the pairs of different sites.

        Returns
        -------
        UniformSPAModel
        """
        h0_matrix = _as_matrix(h0)
        ops = [_as_matrix(op) for op in operators]
        coup = np.asarray(pair_coupling, dtype=float)
        local = sum(
            coup[m, n] * (ops[m] @ ops[n])
            for m, n in itertools.product(range(len(ops)), repeat=2)
        )
        return cls(h0_matrix + local / (2 * n_sites), ops, coup, n_sites, tolerance)

    @property
    def n_fields(self) -> int:
        """Number of attractive modes (static fields)."""
        return len(self.weights)

    # ------------------------------------------------------------------
    # Local problem and weights
    # ------------------------------------------------------------------

    def _local_problem(self, x: np.ndarray, beta: float):
        """Diagonalize the local Hamiltonians ``h(x)`` of an array of fields."""
        local_h = self.h0[None] - np.einsum("gk,kij->gij", x, self.modes)
        eps, vecs = np.linalg.eigh(local_h)
        shifted = np.exp(-beta * (eps - eps[:, :1]))
        zloc = shifted.sum(axis=1)
        return eps, vecs, shifted / zloc[:, None], zloc

    def _rest_response(self, x_full, beta: float, first: int):
        r"""Return the mean and the Kubo-Mori covariance of the modes ``first:``.

        :math:`\langle Q_a\rangle` and
        :math:`\chi_{ab}=\int_0^1\mathrm{tr}[\rho^sQ_a\rho^{1-s}Q_b]-
        \langle Q_a\rangle\langle Q_b\rangle` of the local state of ``h(x)``.
        """
        eps, vecs, pop, _ = self._local_problem(x_full, beta)
        local = np.einsum(
            "gai,kab,gbj->gkij", vecs.conj(), self.modes[first:], vecs, optimize=True
        )
        mean = np.einsum("gkii,gi->gk", local, pop).real
        delta = beta * (
            eps[:, None, :] - eps[:, :, None]
        )  # ln(p_k/p_l) = beta(e_l-e_k)
        diff = pop[:, :, None] - pop[:, None, :]
        small = np.abs(delta) < 1e-9
        safe = np.where(small, 1.0, delta)
        weight = np.where(small, pop[:, :, None], diff / safe)  # logarithmic mean
        # sum_kl Q_a[k,l] Q_b[l,k] w[k,l]; Q_b[l,k] = conj(Q_b[k,l])
        cov = np.einsum("gakl,gbkl,gkl->gab", local, local.conj(), weight).real
        return mean, cov - mean[:, :, None] * mean[:, None, :]

    def _solve_rest(self, x_dom: np.ndarray, beta: float):
        r"""Solve the static fields of the modes that are not integrated.

        For each value of the integrated fields, the others are at the
        maximum of :math:`-N\beta\sum x^2/2v+N\ln\mathrm{tr}\,e^{-\beta h(x)}`,
        that is, :math:`x_a=v_a\langle Q_a\rangle` (a damped Newton
        iteration). Returns the full field, the Gaussian factor
        :math:`\det(1-\beta V\chi)^{-1/2}` (its logarithm) and the mask of
        the points where the solution is a stable maximum.
        """
        count, total = x_dom.shape[1], self.n_fields
        v_rest = self.weights[count:]
        radius = np.array(
            [abs(np.linalg.eigvalsh(m)).max() for m in self.modes[count:]]
        )
        x_rest = np.zeros((len(x_dom), total - count))
        for _ in range(80):
            full = np.concatenate([x_dom, x_rest], axis=1)
            mean, cov = self._rest_response(full, beta, count)
            resid = x_rest - v_rest * mean
            jac = np.eye(total - count)[None] - beta * v_rest[None, :, None] * cov
            stable = np.linalg.eigvalsh(0.5 * (jac + jac.transpose(0, 2, 1))).min(
                axis=1
            )
            newton = np.linalg.solve(jac, resid[:, :, None])[:, :, 0]
            step = np.where((stable > 0.05)[:, None], newton, 0.5 * resid)
            x_rest = x_rest - step
            x_rest = np.clip(x_rest, -v_rest * radius, v_rest * radius)
            if np.abs(resid).max() < 1e-11:
                break
        full = np.concatenate([x_dom, x_rest], axis=1)
        mean, cov = self._rest_response(full, beta, count)
        resid = x_rest - v_rest * mean
        jac = np.eye(total - count)[None] - beta * v_rest[None, :, None] * cov
        eigs = np.linalg.eigvalsh(0.5 * (jac + jac.transpose(0, 2, 1)))
        good = (eigs.min(axis=1) > 1e-6) & (np.abs(resid).max(axis=1) < 1e-7)
        log_det = np.log(np.where(good[:, None], eigs, 1.0)).sum(axis=1)
        return full, -0.5 * log_det, good

    def _log_rpa(self, eps, vecs, pop, beta: float) -> Tuple[np.ndarray, np.ndarray]:
        r"""Return :math:`\ln C_\mathrm{RPA}` and the mask of points where it is valid."""
        dim = self.dim
        ia, ib = np.tril_indices(dim, k=-1)  # eps[ia] >= eps[ib]
        n_pairs = len(ia)
        lam = eps[:, ia] - eps[:, ib]  # (G, n)
        p_alpha = pop[:, ia] - pop[:, ib]
        local = np.einsum(
            "gai,kab,gbj->gkij", vecs.conj(), self.modes, vecs, optimize=True
        )
        # Extended index: (alpha, -alpha); Q_{-alpha} is the other half.
        q_ext = np.concatenate(
            [local[:, :, ia, ib], local[:, :, ib, ia]], axis=2
        )  # (G, k, 2n)
        q_minus = np.concatenate([q_ext[:, :, n_pairs:], q_ext[:, :, :n_pairs]], axis=2)
        lam_ext = np.concatenate([lam, -lam], axis=1)
        p_ext = np.concatenate([p_alpha, -p_alpha], axis=1)
        coupling = np.einsum("k,gks,gkt->gst", self.weights, q_minus, q_ext)
        a_mat = p_ext[:, :, None] * coupling
        idx = np.arange(2 * n_pairs)
        a_mat[:, idx, idx] += lam_ext
        omegas = np.linalg.eigvals(a_mat)  # (G, 2n)
        scale = np.maximum(np.abs(omegas).max(axis=1, keepdims=True), 1e-300)
        real_ok = np.abs(omegas.imag) <= 1e-7 * scale
        imag_ok = np.abs(omegas.real) <= 1e-7 * scale
        # Valid: real, or purely imaginary with beta |omega| < 2 pi.
        s_omega = _sinhc(beta * omegas / 2)
        valid_each = (real_ok | imag_ok) & (s_omega.real > 0)
        valid = valid_each.all(axis=1)
        s_lambda = _sinhc(beta * lam_ext / 2)
        log_c = 0.5 * (
            np.log(s_lambda).sum(axis=1)
            - np.log(np.where(s_omega.real > 0, s_omega.real, 1.0)).sum(axis=1)
        )
        return np.where(valid, log_c, 0.0), valid

    def log_weight(
        self, x: np.ndarray, beta: float, rpa: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        r"""Return the logarithm of the integrand of the CSPA (or of the SPA).

        Parameters
        ----------
        x : numpy.ndarray
            The integrated static fields, shape ``(G, k)`` (or ``(k,)`` for
            one point), the ``k`` modes of largest weight. If ``k`` is less
            than the number of modes, the others are at the saddle point.
        beta : float
            Inverse temperature.
        rpa : bool, default=True
            If False, the plain SPA integrand (no RPA factor).

        Returns
        -------
        log_w : numpy.ndarray
            :math:`\ln W(x)`, including the normalization of the Gaussian
            measure (and, for the modes at the saddle point, the Gaussian
            integral). At the points where the RPA is not valid it is that of
            the SPA.
        valid : numpy.ndarray of bool
            True where the RPA factor is valid and the saddle point of the
            other modes is a stable maximum (always True if ``rpa`` is False
            and all the modes are integrated).
        """
        x = np.atleast_2d(np.asarray(x, dtype=float))
        count = x.shape[1]
        if not 1 <= count <= self.n_fields:
            raise ValueError(
                f"The fields must have between 1 and {self.n_fields} components."
            )
        extra = np.zeros(len(x))
        stable = np.ones(len(x), dtype=bool)
        if count < self.n_fields:
            x, extra, stable = self._solve_rest(x, beta)
        eps, vecs, pop, zloc = self._local_problem(x, beta)
        n = self.n_sites
        log_w = (
            -n * beta * (x**2 / (2 * self.weights)).sum(axis=1)
            + n * (np.log(zloc) - beta * eps[:, 0])
            + 0.5 * np.log(n * beta / (2 * np.pi * self.weights[:count])).sum()
            + extra
        )
        if not rpa:
            return log_w, stable
        log_c, valid = self._log_rpa(eps, vecs, pop, beta)
        return log_w + log_c, valid & stable

    # ------------------------------------------------------------------
    # Quadrature
    # ------------------------------------------------------------------

    def _count(self, numfields: Optional[int]) -> int:
        """Return the number of integrated fields (validated)."""
        count = self.n_fields if numfields is None else int(numfields)
        if not 1 <= count <= self.n_fields:
            raise ValueError(
                f"`numfields` must be between 1 and {self.n_fields} (the number "
                "of attractive modes)."
            )
        if count > MAX_GRID_FIELDS:
            raise NotImplementedError(
                f"The model has {count} fields to integrate: only up to "
                f"{MAX_GRID_FIELDS} can be integrated on a grid (use `numfields` "
                "to integrate the dominant modes and leave the others at the "
                "saddle point)."
            )
        return count

    def _grid(self, beta: float, points: int, count: int):
        """Return the integration grid, the cell volume and the resolution."""
        weights = self.weights[:count]
        radius = np.array(
            [
                abs(np.linalg.eigvalsh(mode)).max() * v
                + 6 * math.sqrt(v / (self.n_sites * beta))
                for mode, v in zip(self.modes[:count], weights)
            ]
        )
        axes = [np.linspace(-r, r, points) for r in radius]
        steps = np.array([a[1] - a[0] for a in axes])
        width = np.sqrt(weights / (self.n_sites * beta))
        mesh = np.meshgrid(*axes, indexing="ij")
        grid = np.stack([m.ravel() for m in mesh], axis=1)
        return grid, float(np.prod(steps)), float((steps / width).max())

    def log_partition(
        self,
        beta: float,
        rpa: bool = True,
        points: int = 61,
        chunk: int = 100_000,
        numfields: Optional[int] = None,
    ) -> SPAResult:
        r"""Return :math:`\ln Z` in the SPA (``rpa=False``) or the CSPA.

        The integral over the static fields is a sum on a regular grid. If
        the RPA breaks down in a region that carries weight, a
        :class:`SPABreakdownWarning` is issued and the saddle point is used
        (see :meth:`saddle_log_partition`).

        With ``numfields`` less than the number of attractive modes, only the
        ``numfields`` modes of largest weight are integrated. The static
        fields of the others are at their saddle point for each value of the
        integrated ones (the self-consistent mean field of the rest), with the
        Gaussian integral around it,
        :math:`\det(1-\beta V\chi)^{-1/2}`, as in the MF+RPA. The RPA
        factor includes all the modes.

        Parameters
        ----------
        beta : float
            Inverse temperature.
        rpa : bool, default=True
            Include the RPA factor.
        points : int, default=61
            Points of the grid in each field.
        chunk : int, default=100000
            Number of points evaluated at once (memory).
        numfields : int, optional
            Number of integrated fields (at most three). The default is all
            the attractive modes.

        Returns
        -------
        SPAResult
        """
        count = self._count(numfields)
        log_z, breakdown, n_points, resolution = self._quadrature(
            beta, rpa, points, chunk, count
        )
        if resolution > 1.0:
            warnings.warn(
                "The grid is coarser than the width of the Gaussian of the "
                "static field; increase `points`.",
                UserWarning,
                stacklevel=2,
            )
        if rpa and breakdown > BREAKDOWN_TOLERANCE:
            warnings.warn(
                f"The RPA breaks down in a region with {breakdown:.1%} of the "
                "weight of the SPA (a frequency is imaginary beyond "
                "beta*|omega| = 2 pi): the saddle point is used.",
                SPABreakdownWarning,
                stacklevel=2,
            )
            result = self.saddle_log_partition(beta, numfields=count)
            result.breakdown_weight = breakdown
            return result
        return SPAResult(log_z, "cspa" if rpa else "spa", breakdown, n_points)

    def _quadrature(
        self, beta: float, rpa: bool, points: int, chunk: int, count: int
    ) -> Tuple[float, float, int, float]:
        """Sum the integrand on the grid.

        Returns ``ln Z``, the fraction of the SPA weight in the points where the
        RPA is not valid (where the integrand is the one of the SPA), the number
        of points and the ratio of the step to the width of the Gaussian.
        """
        grid, cell, resolution = self._grid(beta, points, count)
        logs = np.empty(len(grid))
        base = np.empty(len(grid))
        valid = np.ones(len(grid), dtype=bool)
        for start in range(0, len(grid), chunk):
            part = grid[start : start + chunk]
            base[start : start + chunk], _ = self.log_weight(part, beta, rpa=False)
            if rpa:
                logs[start : start + chunk], valid[start : start + chunk] = (
                    self.log_weight(part, beta, rpa=True)
                )
            else:
                logs[start : start + chunk] = base[start : start + chunk]
        breakdown = 0.0
        if not valid.all():
            weight = np.exp(base - base.max())
            breakdown = float(weight[~valid].sum() / weight.sum())
        top = logs.max()
        log_z = top + math.log(np.exp(logs - top).sum() * cell)
        return log_z, breakdown, len(grid), resolution

    # ------------------------------------------------------------------
    # Saddle point
    # ------------------------------------------------------------------

    def _hessian(self, x: np.ndarray, beta: float, step: float = 1e-4) -> np.ndarray:
        """Hessian of the logarithm of the Hartree weight (finite differences)."""
        k = len(x)
        hess = np.empty((k, k))

        def f(point):
            return self.log_weight(point, beta, rpa=False)[0][0]

        for a in range(k):
            for b in range(a, k):
                ea, eb = np.eye(k)[a] * step, np.eye(k)[b] * step
                hess[a, b] = hess[b, a] = (
                    f(x + ea + eb) - f(x + ea - eb) - f(x - ea + eb) + f(x - ea - eb)
                ) / (4 * step**2)
        return hess

    def saddle_log_partition(
        self, beta: float, points: int = 41, numfields: Optional[int] = None
    ) -> SPAResult:
        r"""Return :math:`\ln Z` of the saddle point of the static integral (MF+RPA).

        The maxima of the Hartree weight (found on a coarse grid and refined)
        are summed with the Gaussian integral around each one and the RPA
        factor evaluated there,
        :math:`Z=\sum_{x^*} W(x^*)\,(2\pi)^{k/2}\det(-\nabla^2\ln W)^{-1/2}`.
        This is the MF+RPA of :cite:t:`Canosa2010SPA` (Eq. (5.24) of
        :cite:t:`MateraThesis`), valid when the maxima are isolated and well
        separated. If the Hessian at a maximum is singular (a flat direction
        of the static integral, because the model has a continuous symmetry,
        as the XXZ model), the Gaussian integral is not defined: this is a
        limitation of the Laplace approximation, not of the RPA, which is
        well defined there (the quadrature of :meth:`log_partition` handles
        the degenerate manifold). A warning is issued and the quadrature is
        used instead.

        Parameters
        ----------
        beta : float
            Inverse temperature.
        points : int, default=41
            Points of the grid used to look for the maxima.
        numfields : int, optional
            Number of fields on which the maxima are searched (see
            :meth:`log_partition`); the others are at their saddle point for
            each of them. The default is all the attractive modes.

        Returns
        -------
        SPAResult
        """
        from scipy import ndimage  # pylint: disable=import-outside-toplevel

        count = self._count(numfields)
        grid, _, _ = self._grid(beta, points, count)
        base, _ = self.log_weight(grid, beta, rpa=False)
        shape = (points,) * count
        cube = base.reshape(shape)
        is_max = cube == ndimage.maximum_filter(cube, size=3, mode="nearest")
        is_max &= cube > cube.max() - 40  # discard negligible local maxima
        candidates = grid[is_max.ravel()]
        # The best few: each one costs an optimization.
        candidates = candidates[
            np.argsort(-base[is_max.ravel()])[:MAX_SADDLE_CANDIDATES]
        ]
        found: list = []
        for start in candidates:
            res = optimize.minimize(
                lambda point: -self.log_weight(point, beta, rpa=False)[0][0],
                start,
                method="BFGS",
                options={"gtol": 1e-9},
            )
            point = res.x
            if not any(np.linalg.norm(point - other) < 1e-4 for other in found):
                found.append(point)
        terms = []
        singular = False
        for point in found:
            hess = self._hessian(point, beta)
            eigenvalues = np.linalg.eigvalsh(-hess)
            if eigenvalues.min() <= 1e-8 * max(1.0, eigenvalues.max()):
                singular = True
                continue
            log_w, valid = self.log_weight(point, beta, rpa=True)
            if not valid[0]:
                log_w, _ = self.log_weight(point, beta, rpa=False)
            terms.append(
                log_w[0]
                + 0.5 * count * math.log(2 * math.pi)
                - 0.5 * np.log(eigenvalues).sum()
            )
        if singular or not terms:
            warnings.warn(
                "The Hessian at a maximum of the static integral is singular "
                "(a flat direction, from a continuous symmetry of the model): "
                "the Gaussian (Laplace) integral is not defined there. The "
                "quadrature is used, with the weight of the SPA in the points "
                "where the RPA is not valid.",
                SPABreakdownWarning,
                stacklevel=2,
            )
            log_z, breakdown, n_points, _ = self._quadrature(
                beta, True, points, 100_000, count
            )
            return SPAResult(log_z, "cspa", breakdown, n_points)
        top = max(terms)
        log_z = top + math.log(sum(math.exp(t - top) for t in terms))
        return SPAResult(log_z, "saddle", 0.0, 0)

    # ------------------------------------------------------------------
    # Thermodynamics
    # ------------------------------------------------------------------

    def energy(
        self,
        beta: float,
        rpa: bool = True,
        points: int = 61,
        delta: float = 1e-3,
        numfields: Optional[int] = None,
    ) -> float:
        r"""Return the energy :math:`E=-\partial\ln Z/\partial\beta`.

        Computed by a centered finite difference of
        :meth:`log_partition` with a relative step ``delta`` in :math:`\beta`.

        Parameters
        ----------
        beta : float
            Inverse temperature.
        rpa : bool, default=True
            Include the RPA factor.
        points : int, default=61
            Points of the grid in each field.
        delta : float, default=1e-3
            Relative step of the finite difference.
        numfields : int, optional
            Number of integrated fields (see :meth:`log_partition`).

        Returns
        -------
        float
        """
        step = delta * beta
        up = self.log_partition(beta + step, rpa, points, numfields=numfields).log_z
        down = self.log_partition(beta - step, rpa, points, numfields=numfields).log_z
        return -(up - down) / (2 * step)

    def exact_log_partition(self, beta: float, max_dim: int = 2**12) -> float:
        r"""Return the exact :math:`\ln Z` by diagonalizing :math:`H` (small :math:`N`).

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
            If :math:`d^N` is larger than ``max_dim``.
        """
        n, dim = self.n_sites, self.dim
        if dim**n > max_dim:
            raise ValueError(f"The Hilbert space has dimension {dim**n} > {max_dim}.")
        ident = np.eye(dim)

        def site(op, i):
            mats = [ident] * n
            mats[i] = op
            out = mats[0]
            for mat in mats[1:]:
                out = np.kron(out, mat)
            return out

        ham = sum(site(self.h0, i) for i in range(n))
        for mode, weight in zip(self.modes, self.weights):
            total = sum(site(mode, i) for i in range(n))
            ham = ham - weight / (2 * n) * (total @ total)
        energies = np.linalg.eigvalsh(ham)
        shifted = -beta * (energies - energies[0])
        return float(-beta * energies[0] + np.log(np.exp(shifted).sum()))
