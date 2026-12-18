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

Only the modes with :math:`v_\nu>0` (attractive) are integrated over a static
field. Up to three fields are integrated on a grid; if there are more
attractive modes, or to reduce the cost, ``numfields`` integrates the modes of
largest weight and leaves the static fields of the others at the saddle point
of the integral for each value of the integrated ones (the mean field of the
rest, with its Gaussian fluctuations). With more than three fields the
integral is sampled with a Metropolis algorithm
(:meth:`UniformSPAModel.sample`), and the averages are the mean over the
samples of the derivative of :math:`\ln W(x)` with respect to a parameter at
fixed :math:`x` (:meth:`UniformSPAModel.sampled_expectation`,
:meth:`UniformSPAModel.sampled_energy`).

The repulsive modes (:math:`v_\nu<0`) are never integrated: they are at the
saddle point, as the non-integrated attractive modes. With
:math:`x_\nu=v_\nu\langle Q_\nu\rangle` the mean field is the repulsive Hartree
term, the Gaussian factor of the fluctuations around it is
:math:`\det(1-\beta V\chi)^{-1/2}=\det(1+\beta|V|\chi)^{-1/2}\le1`
(always stable), and the RPA includes them with their sign. For a fully
connected system the repulsive mode is the uniform one, a single collective
field.
"""

from __future__ import annotations

import itertools
import math
import warnings
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
from scipy import optimize

__all__ = ["SPABreakdownWarning", "SPAResult", "SPASamples", "UniformSPAModel"]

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
        ``"spa"``, ``"cspa"`` (SPA+RPA by quadrature), ``"saddle"``
        (saddle point plus RPA) or ``"sampled"`` (Monte Carlo).
    breakdown_weight : float
        Fraction of the weight of the integrand of the SPA that is in points
        where the RPA breaks down (0 if the RPA was not used).
    n_points : int
        Number of points of the quadrature (0 for the saddle point), or
        number of samples of the Monte Carlo estimate.
    error : float
        Statistical error of ``log_z`` (0 for the quadrature).
    """

    log_z: float
    method: str
    breakdown_weight: float = 0.0
    n_points: int = 0
    error: float = 0.0


@dataclass
class SPASamples:
    r"""Metropolis samples of the static fields with the weight of the integrand.

    Attributes
    ----------
    x : numpy.ndarray
        The fields, shape ``(chains, steps, k)``, after the burn-in.
    log_w : numpy.ndarray
        :math:`\ln W(x)` of each sample, shape ``(chains, steps)``.
    valid : numpy.ndarray of bool
        False where the RPA is not valid (the weight is the one of the SPA).
    beta : float
        Inverse temperature.
    rpa : bool
        If the weight includes the RPA factor.
    acceptance : float
        Mean acceptance of the proposals after the burn-in.
    """

    x: np.ndarray
    log_w: np.ndarray
    valid: np.ndarray
    beta: float
    rpa: bool
    acceptance: float

    @property
    def breakdown(self) -> float:
        """Fraction of the samples where the RPA is not valid."""
        return float(1.0 - self.valid.mean())

    @property
    def rhat(self) -> float:
        r"""Gelman-Rubin statistic (largest over the fields).

        Values close to 1 indicate that the chains agree. Chains trapped in
        different maxima of the weight give much larger values.
        """
        chains, steps, _ = self.x.shape
        if chains < 2 or steps < 2:
            return float("nan")
        means = self.x.mean(axis=1)
        within = self.x.var(axis=1, ddof=1).mean(axis=0)
        between = steps * means.var(axis=0, ddof=1)
        var = (steps - 1) / steps * within + between / steps
        ratio = np.sqrt(var / np.maximum(within, 1e-300))
        return float(ratio.max())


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


class _SPABase:
    """Methods of the SPA and SPA+RPA that do not depend on the geometry.

    The subclasses define ``weights`` (the weights of the modes: the
    attractive ones first, in decreasing order, then the repulsive ones),
    ``n_sites``, :meth:`log_weight`, :meth:`_width` and :meth:`_reach`.
    """

    weights: np.ndarray
    n_sites: int

    def log_weight(
        self, x: np.ndarray, beta: float, rpa: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        r"""Return :math:`\ln W(x)` and the mask of valid points (subclass)."""
        raise NotImplementedError

    def _width(self, beta: float, count: int) -> np.ndarray:
        """Return the width of the Gaussian of each of the first ``count`` fields."""
        raise NotImplementedError

    def _reach(self, count: int) -> np.ndarray:
        """Return the largest value of the saddle point of each of the first fields."""
        raise NotImplementedError

    def _rest_radius(self, first: int) -> np.ndarray:
        """Return the largest absolute average of the modes ``first:`` (subclass)."""
        raise NotImplementedError

    def _rest_response(self, x_full, beta: float, first: int):
        """Return the mean and covariance of the modes ``first:`` (subclass)."""
        raise NotImplementedError

    @property
    def n_fields(self) -> int:
        """Number of attractive modes (static fields that can be integrated)."""
        return int((self.weights > 0).sum())

    @property
    def n_repulsive(self) -> int:
        """Number of repulsive modes (always at the saddle point)."""
        return int((self.weights < 0).sum())

    def _count(self, numfields: Optional[int], grid: bool = True) -> int:
        """Return the number of integrated fields (validated)."""
        count = self.n_fields if numfields is None else int(numfields)
        if not min(1, self.n_fields) <= count <= self.n_fields:
            raise ValueError(
                f"`numfields` must be between {min(1, self.n_fields)} and "
                f"{self.n_fields} (the number of attractive modes)."
            )
        if grid and count > MAX_GRID_FIELDS:
            raise NotImplementedError(
                f"The model has {count} fields to integrate: only up to "
                f"{MAX_GRID_FIELDS} can be integrated on a grid (use `numfields` "
                "to integrate the dominant modes and leave the others at the "
                "saddle point)."
            )
        return count

    def _box(self, beta: float, count: int) -> np.ndarray:
        """Return the half widths of the region where the fields are integrated."""
        return self._reach(count) + 6 * self._width(beta, count)

    def _grid(self, beta: float, points: int, count: int):
        """Return the integration grid, the cell volume and the resolution."""
        radius = self._box(beta, count)
        axes = [np.linspace(-r, r, points) for r in radius]
        steps = np.array([a[1] - a[0] for a in axes])
        width = self._width(beta, count)
        mesh = np.meshgrid(*axes, indexing="ij")
        grid = np.stack([m.ravel() for m in mesh], axis=1)
        return grid, float(np.prod(steps)), float((steps / width).max())

    def _saddle_only(self, beta: float, rpa: bool) -> SPAResult:
        """Return the result of a model with no attractive mode (nothing to integrate)."""
        log_w, valid = self.log_weight(np.zeros((1, 0)), beta, rpa=rpa)
        if rpa and not valid[0]:
            warnings.warn(
                "The RPA breaks down (a frequency is imaginary beyond "
                "beta*|omega| = 2 pi) or the mean field of the repulsive "
                "modes is unstable.",
                SPABreakdownWarning,
                stacklevel=3,
            )
        weight = 0.0 if valid[0] or not rpa else 1.0
        return SPAResult(float(log_w[0]), "saddle", weight, 0)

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
        (see :meth:`saddle_log_partition`). If the modes that are not integrated
        are unstable at zero field (the temperature is below the one at which
        they order) a warning asks for more integrated fields: otherwise the
        saddle point of the rest jumps between branches and the sum does not
        converge with the grid.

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
        if count == 0:
            return self._saddle_only(beta, rpa)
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
        if (
            count < self.n_fields
            and not self._solve_rest(np.zeros((1, count)), beta)[2][0]
        ):
            warnings.warn(
                "The modes that are not integrated are unstable at zero static "
                "field (they order below this temperature): their saddle point "
                "jumps between branches and the integral depends on the grid; "
                "increase `numfields`.",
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
        if count == 0:
            return self._saddle_only(beta, True)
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

    def sample(
        self,
        beta: float,
        steps: int = 400,
        chains: int = 32,
        burn: int = 400,
        rpa: bool = True,
        numfields: Optional[int] = None,
        seed: Optional[int] = None,
        jump: float = 0.1,
    ) -> SPASamples:
        r"""Sample the static fields with the weight of the SPA (or CSPA).

        Independent chains evolve together (the weight of all of them is
        evaluated in a single call). The proposals are Gaussian steps in each
        field, with a width that adapts during the burn-in to an acceptance of
        about 30%; with probability ``jump`` the step is ten times wider, which
        helps the chains to cross between maxima of the weight. The chains
        start at uniform random points of the region where the weight is
        relevant. There is no limit to the number of fields.

        The samples are used by :meth:`sampled_expectation` and
        :meth:`sampled_energy`. The sampling gives the averages, not
        :math:`\ln Z`. Maxima separated by a barrier that the chains do not
        cross are not weighted correctly: check ``rhat`` of the result.

        Parameters
        ----------
        beta : float
            Inverse temperature.
        steps : int, default=400
            Steps of each chain kept after the burn-in.
        chains : int, default=32
            Number of independent chains.
        burn : int, default=400
            Steps discarded at the beginning (the step width adapts in them).
        rpa : bool, default=True
            Include the RPA factor in the weight.
        numfields : int, optional
            Number of sampled fields (the modes of largest weight); the others
            are at their saddle point, as in :meth:`log_partition`. The default
            is all the attractive modes.
        seed : int, optional
            Seed of the random number generator.
        jump : float, default=0.1
            Probability of a wide proposal.

        Returns
        -------
        SPASamples

        Raises
        ------
        ValueError
            If ``steps``, ``chains`` or ``burn`` are not positive, or
            ``numfields`` is out of range.
        """
        if steps < 1 or chains < 1 or burn < 0:
            raise ValueError(
                "`steps` and `chains` must be positive, `burn` not negative."
            )
        count = self._count(numfields, grid=False)
        if count == 0:
            raise ValueError(
                "The model has no attractive mode: there is nothing to sample."
            )
        rng = np.random.default_rng(seed)
        radius = self._box(beta, count)
        width = self._width(beta, count)
        x = rng.uniform(-1.0, 1.0, size=(chains, count)) * radius
        log_w, valid = self.log_weight(x, beta, rpa=rpa)
        # Points where the weight is not defined are never accepted: start at
        # the center if a random point is not stable.
        bad = ~np.isfinite(log_w)
        if bad.any():
            x[bad] = 0.0
            log_w, valid = self.log_weight(x, beta, rpa=rpa)
        scale = 1.0
        kept_x = np.empty((chains, steps, count))
        kept_w = np.empty((chains, steps))
        kept_valid = np.empty((chains, steps), dtype=bool)
        accepted = 0.0
        block = 0.0
        for step in range(burn + steps):
            wide = np.where(rng.random(chains) < jump, 10.0, 1.0)[:, None]
            proposal = x + scale * wide * width * rng.standard_normal((chains, count))
            new_w, new_valid = self.log_weight(proposal, beta, rpa=rpa)
            take = np.log(rng.random(chains)) < new_w - log_w
            take &= np.isfinite(new_w)
            x = np.where(take[:, None], proposal, x)
            log_w = np.where(take, new_w, log_w)
            valid = np.where(take, new_valid, valid)
            rate = take.mean()
            if step < burn:
                block += rate
                if (step + 1) % 25 == 0:
                    scale *= math.exp(block / 25 - 0.3)
                    block = 0.0
            else:
                accepted += rate
                kept_x[:, step - burn] = x
                kept_w[:, step - burn] = log_w
                kept_valid[:, step - burn] = valid
        return SPASamples(kept_x, kept_w, kept_valid, beta, rpa, accepted / steps)

    def _direct_log_partition(
        self,
        beta: float,
        count: int,
        rpa: bool,
        n_samples: int,
        rng: np.random.Generator,
        chunk: int = 20_000,
    ) -> Tuple[float, float, float]:
        r"""Estimate :math:`\ln Z` as an average over the Gaussian measure.

        :math:`Z=\int p_0(x)F(x)dx`, with :math:`p_0` the normalized Gaussian
        of the static fields and :math:`F=W/p_0`. Returns the estimate, its
        error and the fraction of effective samples.
        """
        width = self._width(beta, count)
        logs = np.empty(n_samples)
        for start in range(0, n_samples, chunk):
            size = min(chunk, n_samples - start)
            x = rng.standard_normal((size, count)) * width
            log_w, _ = self.log_weight(x, beta, rpa=rpa)
            log_p0 = (
                -0.5 * (x / width) ** 2 - np.log(width * math.sqrt(2 * math.pi))
            ).sum(axis=1)
            logs[start : start + size] = log_w - log_p0
        top = logs.max()
        weight = np.exp(logs - top)
        log_z = top + math.log(weight.mean())
        ess = weight.sum() ** 2 / (weight**2).sum()
        error = math.sqrt(max(1.0 / ess - 1.0 / n_samples, 0.0))
        return log_z, error, ess / n_samples

    def sampled_log_partition(
        self,
        beta: float,
        beta_start: Optional[float] = None,
        points: int = 16,
        n_direct: int = 50_000,
        min_ess: float = 0.2,
        steps: int = 300,
        chains: int = 32,
        burn: int = 300,
        rpa: bool = True,
        numfields: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> SPAResult:
        r"""Estimate :math:`\ln Z` with Monte Carlo (any number of fields).

        The Metropolis samples give averages, not the normalization of the
        weight. :math:`\ln Z` is obtained in two steps:

        1. At a high temperature :math:`\beta_0` it is the average
           :math:`Z=\langle F\rangle_{p_0}` over the normalized Gaussian
           measure of the static fields, sampled directly. It is accurate while
           the weight overlaps with the Gaussian (the fraction of effective
           samples is large), which fails at low temperature.
        2. Then :math:`\ln Z(\beta)=\ln Z(\beta_0)-\int_{\beta_0}^{\beta}E\,d\beta'`
           with the energy of :meth:`sampled_energy` at ``points`` values of
           :math:`\beta'` (trapezoidal rule).

        Parameters
        ----------
        beta : float
            Inverse temperature.
        beta_start : float, optional
            Inverse temperature :math:`\beta_0` of the direct estimate. By
            default, the largest of ``beta``, ``beta/2``, ``beta/4``... where
            the fraction of effective samples is at least ``min_ess``.
        points : int, default=16
            Number of values of :math:`\beta'` from ``beta_start`` to ``beta``
            (including both).
        n_direct : int, default=50000
            Samples of the direct estimate.
        min_ess : float, default=0.2
            Minimum fraction of effective samples to accept ``beta_start``.
        steps, chains, burn : int
            Metropolis parameters of each :math:`\beta'` (see :meth:`sample`).
        rpa : bool, default=True
            Include the RPA factor.
        numfields : int, optional
            Number of sampled fields (see :meth:`sample`).
        seed : int, optional
            Seed of the random number generator.

        Returns
        -------
        SPAResult
            ``method="sampled"``. ``error`` combines the statistical error of
            the direct estimate and of the energies; it does not include the
            error of the trapezoidal rule (increase ``points``).

        Raises
        ------
        ValueError
            If ``beta_start`` is not smaller than ``beta`` or ``points < 2``.
        """
        count = self._count(numfields, grid=False)
        if count == 0:
            return self._saddle_only(beta, rpa)
        rng = np.random.default_rng(seed)
        if beta_start is None:
            start = beta
            while True:
                log_z0, err0, fraction = self._direct_log_partition(
                    start, count, rpa, n_direct, rng
                )
                if fraction >= min_ess or start < 1e-3 * beta:
                    break
                start /= 2
            if start == beta:
                return SPAResult(log_z0, "sampled", 0.0, n_direct, err0)
        else:
            if not 0 < beta_start < beta:
                raise ValueError("`beta_start` must be positive and less than `beta`.")
            if points < 2:
                raise ValueError("`points` must be at least 2.")
            start = beta_start
            log_z0, err0, _ = self._direct_log_partition(
                start, count, rpa, n_direct, rng
            )
        if points < 2:
            raise ValueError("`points` must be at least 2.")
        grid = np.linspace(start, beta, points)
        energy = np.empty(points)
        error = np.empty(points)
        breakdown = 0.0
        for index, value in enumerate(grid):
            samples = self.sample(
                value,
                steps=steps,
                chains=chains,
                burn=burn,
                rpa=rpa,
                numfields=numfields,
                seed=int(rng.integers(2**31)),
            )
            breakdown = max(breakdown, samples.breakdown)
            energy[index], error[index] = self.sampled_energy(samples)
        coefficient = np.zeros(points)
        coefficient[:-1] += 0.5 * np.diff(grid)
        coefficient[1:] += 0.5 * np.diff(grid)
        log_z = log_z0 - float(coefficient @ energy)
        total = math.sqrt(err0**2 + float(((coefficient * error) ** 2).sum()))
        return SPAResult(
            log_z, "sampled", breakdown, n_direct + points * steps * chains, total
        )

    def _check_samples(self, samples: SPASamples) -> None:
        """Warn if the RPA is not valid in a relevant part of the samples."""
        if samples.rpa and samples.breakdown > BREAKDOWN_TOLERANCE:
            warnings.warn(
                f"The RPA breaks down in {samples.breakdown:.1%} of the samples "
                "(the weight of the SPA is used there): the averages are not "
                "reliable.",
                SPABreakdownWarning,
                stacklevel=3,
            )

    @staticmethod
    def _chain_average(values: np.ndarray) -> Tuple[float, float]:
        """Return the mean over samples and its error (spread of the chains)."""
        per_chain = values.mean(axis=1)
        error = (
            per_chain.std(ddof=1) / math.sqrt(len(per_chain))
            if len(per_chain) > 1
            else float("nan")
        )
        return float(per_chain.mean()), float(error)

    def sampled_energy(
        self, samples: SPASamples, delta: float = 1e-3
    ) -> Tuple[float, float]:
        r"""Return the energy of the system from the samples.

        :math:`E=-\partial_\beta\ln Z=-\langle\partial_\beta\ln W(x)\rangle`,
        with the derivative at fixed :math:`x`.

        Parameters
        ----------
        samples : SPASamples
            Result of :meth:`sample`.
        delta : float, default=1e-3
            Relative step in :math:`\beta`.

        Returns
        -------
        energy, error : float
            The estimate and its statistical error.
        """
        self._check_samples(samples)
        chains, steps, count = samples.x.shape
        flat = samples.x.reshape(-1, count)
        step = delta * samples.beta
        up = self.log_weight(flat, samples.beta + step, rpa=samples.rpa)[0]
        down = self.log_weight(flat, samples.beta - step, rpa=samples.rpa)[0]
        values = (-(up - down) / (2 * step)).reshape(chains, steps)
        return self._chain_average(values)

    def thermodynamics(
        self, beta: float, delta: float = 1e-2, **options
    ) -> Dict[str, float]:
        r"""Return the free energy, energy, entropy and specific heat.

        The derivatives of :math:`\ln Z` with respect to :math:`\beta` are
        centered finite differences with a relative step ``delta``.

        Parameters
        ----------
        beta : float
            Inverse temperature.
        delta : float, default=1e-2
            Relative step in :math:`\beta`.
        **options
            ``rpa``, ``points``, ``numfields``: see :meth:`log_partition`.

        Returns
        -------
        dict
            ``log_z``, ``free_energy`` (:math:`-\ln Z/\beta`), ``energy``,
            ``entropy`` (:math:`\ln Z+\beta E`) and ``specific_heat``
            (:math:`\beta^2\partial^2_\beta\ln Z`), all of the whole system.
        """
        step = delta * beta
        center = self.log_partition(beta, **options).log_z
        up = self.log_partition(beta + step, **options).log_z
        down = self.log_partition(beta - step, **options).log_z
        energy = -(up - down) / (2 * step)
        return {
            "log_z": center,
            "free_energy": -center / beta,
            "energy": energy,
            "entropy": center + beta * energy,
            "specific_heat": beta**2 * (up - 2 * center + down) / step**2,
        }

    def _derivative(self, build, beta, step, **options) -> float:
        """Centered derivative of ln Z along the perturbation ``build(t)``."""
        up = build(step).log_partition(beta, **options).log_z
        down = build(-step).log_partition(beta, **options).log_z
        return (up - down) / (2 * step)

    def _solve_rest(self, x_dom: np.ndarray, beta: float):
        r"""Solve the static fields of the modes that are not integrated.

        For each value of the integrated fields, the others are at the
        maximum of :math:`-N\beta\sum x^2/2v+N\ln\mathrm{tr}\,e^{-\beta h(x)}`,
        that is, :math:`x_a=v_a\langle Q_a\rangle` (a damped Newton
        iteration). Returns the full field, the Gaussian factor
        :math:`\det(1-\beta V\chi)^{-1/2}` (its logarithm) and the mask of
        the points where the solution is a stable maximum.
        """
        count, total = x_dom.shape[1], len(self.weights)
        v_rest = self.weights[count:]
        radius = self._rest_radius(count)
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
            good_step = stable > 0.05
            step = np.where(good_step[:, None], newton, 0.5 * resid)
            if np.abs(resid).max() < 1e-11:
                break
            x_rest = self._backtrack(
                x_dom, x_rest, step, resid, good_step, v_rest, radius, beta, count
            )
        full = np.concatenate([x_dom, x_rest], axis=1)
        mean, cov = self._rest_response(full, beta, count)
        resid = x_rest - v_rest * mean
        jac = np.eye(total - count)[None] - beta * v_rest[None, :, None] * cov
        eigs = np.linalg.eigvalsh(0.5 * (jac + jac.transpose(0, 2, 1)))
        good = (eigs.min(axis=1) > 1e-6) & (np.abs(resid).max(axis=1) < 1e-7)
        log_det = np.log(np.where(good[:, None], eigs, 1.0)).sum(axis=1)
        return full, -0.5 * log_det, good

    def _backtrack(
        self,
        x_dom,
        x_rest,
        step,
        resid,
        descent,
        v_rest,
        radius,
        beta: float,
        count: int,
    ) -> np.ndarray:
        """Move the fields of the rest along the Newton step, halving it if needed.

        The Newton direction of the residual of the saddle-point equations is a
        descent direction of its norm. A full step may overshoot when the
        response is steep (a repulsive mode at low temperature), so the step is
        halved, point by point, until the norm decreases. The steps that are
        not Newton steps (an unstable point) are taken as they are.
        """
        bound = abs(v_rest) * radius
        new = np.clip(x_rest - step, -bound, bound)
        todo = descent.copy()
        norm0 = np.linalg.norm(resid, axis=1)
        factor = 1.0
        for _ in range(10):
            idx = np.flatnonzero(todo)
            if not len(idx):
                break
            trial = np.clip(x_rest[idx] - factor * step[idx], -bound, bound)
            full = np.concatenate([x_dom[idx], trial], axis=1)
            mean, _ = self._rest_response(full, beta, count)
            norm = np.linalg.norm(trial - v_rest * mean, axis=1)
            accepted = norm < norm0[idx]
            new[idx] = trial
            todo[idx[accepted]] = False
            factor /= 2
        return new


class UniformSPAModel(_SPABase):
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
        # Data to rebuild the model with a perturbation (see ``expectation``).
        self._operators = list(ops)
        self._coupling = coup
        self._bare_h0 = self.h0 - sum(
            coup[m, n] * (ops[m] @ ops[n])
            for m, n in itertools.product(range(len(ops)), repeat=2)
        ) / (2 * n_sites)
        self._tolerance = tolerance
        # Attractive modes first, by decreasing weight; then the repulsive ones
        # by decreasing magnitude (they are never integrated).
        keep = np.abs(weights) > tolerance * scale
        order = np.array(
            sorted(
                (i for i in range(len(weights)) if keep[i]),
                key=lambda i: (weights[i] < 0, -abs(weights[i])),
            ),
            dtype=int,
        )
        self.dim = dim
        self.n_sites = int(n_sites)
        #: Weights :math:`v_\nu` of the modes: the attractive ones
        #: (:math:`v_\nu>0`) in decreasing order and then the repulsive ones.
        self.weights: np.ndarray = weights[order]
        #: The collective operators :math:`Q_\nu` (local part), ``(m, d, d)``.
        self.modes: np.ndarray = np.einsum("mk,mij->kij", vectors[:, order], ops)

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

    def _width(self, beta: float, count: int) -> np.ndarray:
        """Return the width of the Gaussian of each of the first ``count`` fields."""
        return np.sqrt(self.weights[:count] / (self.n_sites * beta))

    def _reach(self, count: int) -> np.ndarray:
        """Return the largest value of the saddle point of each of the first fields."""
        return np.array(
            [
                abs(np.linalg.eigvalsh(mode)).max() * v
                for mode, v in zip(self.modes[:count], self.weights[:count])
            ]
        )

    def _rest_radius(self, first: int) -> np.ndarray:
        """Return the largest absolute average of the modes ``first:``."""
        return np.array([abs(np.linalg.eigvalsh(m)).max() for m in self.modes[first:]])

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
        if not min(1, self.n_fields) <= count <= self.n_fields:
            raise ValueError(
                f"The fields must have between {min(1, self.n_fields)} and "
                f"{self.n_fields} components."
            )
        extra = np.zeros(len(x))
        stable = np.ones(len(x), dtype=bool)
        if count < len(self.weights):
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

    # ------------------------------------------------------------------
    # Saddle point
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Thermodynamics
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Metropolis sampling
    # ------------------------------------------------------------------

    def sampled_expectation(
        self, samples: SPASamples, operator: Any, delta: float = 1e-3
    ) -> Tuple[float, float]:
        r"""Return :math:`\langle A\rangle` per site from the samples.

        The average is :math:`\partial_t\ln Z/(\beta N)` for
        :math:`h^0\to h^0-tA`, that is, the mean over the samples of
        :math:`\partial_t\ln W(x;t)/(\beta N)`. The derivative is taken at
        the same :math:`x` of each sample, so it has no statistical noise: it
        includes the contribution of the RPA factor and of the fields at the
        saddle point, and it is the same average as :meth:`expectation`.

        Parameters
        ----------
        samples : SPASamples
            Result of :meth:`sample`.
        operator : array-like
            The Hermitian local operator :math:`A`.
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
        step = delta / (samples.beta * max(np.linalg.norm(matrix, 2), 1e-300))
        chains, steps, count = samples.x.shape
        flat = samples.x.reshape(-1, count)
        up = self._perturbed(local=-step * matrix).log_weight(
            flat, samples.beta, rpa=samples.rpa
        )[0]
        down = self._perturbed(local=step * matrix).log_weight(
            flat, samples.beta, rpa=samples.rpa
        )[0]
        values = ((up - down) / (2 * step)).reshape(chains, steps)
        mean, error = self._chain_average(values)
        scale = samples.beta * self.n_sites
        return mean / scale, error / scale

    # ------------------------------------------------------------------
    # Observables
    # ------------------------------------------------------------------

    def _perturbed(
        self,
        local: Optional[np.ndarray] = None,
        coupling: Optional[np.ndarray] = None,
    ) -> "UniformSPAModel":
        """Return the model with ``local`` added to h0 and ``coupling`` to V.

        The coupling is the one of the pairs of different sites (the terms with
        equal site are kept in the local Hamiltonian).
        """
        bare = self._bare_h0 if local is None else self._bare_h0 + local
        pair = self._coupling if coupling is None else self._coupling + coupling
        return UniformSPAModel.from_pair_couplings(
            bare, self._operators, pair, self.n_sites, self._tolerance
        )

    def expectation(
        self,
        operator: Any,
        beta: float,
        delta: float = 1e-3,
        **options,
    ) -> float:
        r"""Return the average of a local operator per site, :math:`\langle A\rangle`.

        It is the derivative of :math:`\ln Z` with respect to a field that
        couples to :math:`A`: for :math:`h^0\to h^0-tA`,
        :math:`\partial_t\ln Z=\beta\langle\sum_iA_i\rangle`. Because the
        derivative is taken of the same approximation, the result is
        consistent with :meth:`log_partition` (SPA or CSPA), and it needs no
        other formula for the RPA corrections.

        Parameters
        ----------
        operator : array-like
            The Hermitian local operator :math:`A`, ``(d, d)``.
        beta : float
            Inverse temperature.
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
        scale = max(np.linalg.norm(matrix, 2), 1e-300)
        step = delta / (beta * scale)
        derivative = self._derivative(
            lambda t: self._perturbed(local=-t * matrix), beta, step, **options
        )
        # h0 -> h0 - t A gives d lnZ / dt = beta <sum_i A_i>.
        return derivative / (beta * self.n_sites)

    def correlation(
        self,
        first: int,
        second: int,
        beta: float,
        delta: float = 1e-3,
        **options,
    ) -> float:
        r"""Return :math:`\langle O^\mu_iO^\nu_j\rangle` for two different sites.

        ``first`` and ``second`` are the indices (:math:`\mu,\nu`) in the list
        ``operators`` of the model. All the pairs of different sites have the
        same value. It is the derivative of :math:`\ln Z` with respect to the
        coupling :math:`J_{\mu\nu}` of the Hamiltonian
        :math:`-\frac{1}{2N}\sum_{i\neq j}J_{\mu\nu}O^\mu_iO^\nu_j`.

        Parameters
        ----------
        first, second : int
            Indices of the operators.
        beta : float
            Inverse temperature.
        delta : float, default=1e-3
            Step of the finite difference, relative to the largest coupling.
        **options
            ``rpa``, ``points``, ``numfields``: see :meth:`log_partition`.

        Returns
        -------
        float

        Raises
        ------
        ValueError
            If the indices are out of range or there is a single site.
        """
        size = len(self._operators)
        if not (0 <= first < size and 0 <= second < size):
            raise ValueError(f"The indices must be between 0 and {size - 1}.")
        if self.n_sites < 2:
            raise ValueError("The correlation needs at least two sites.")
        direction = np.zeros((size, size))
        direction[first, second] += 1.0
        direction[second, first] += 1.0
        if first == second:
            direction /= 2
        step = delta * max(np.abs(self._coupling).max(), 1e-300)
        derivative = self._derivative(
            lambda t: self._perturbed(coupling=t * direction), beta, step, **options
        )
        factor = 2.0 if first == second else 1.0
        return factor * derivative / (beta * (self.n_sites - 1))

    def _dense_state(self, beta: float):
        """Return the thermal density matrix and the operator of a site."""
        n, dim = self.n_sites, self.dim
        ident = np.eye(dim)

        def site(op, i):
            mats = [ident] * n
            mats[i] = op
            out = mats[0]
            for mat in mats[1:]:
                out = np.kron(out, mat)
            return out

        ham = np.add.reduce([site(self.h0, i) for i in range(n)]).astype(complex)
        for mode, weight in zip(self.modes, self.weights):
            total = np.add.reduce([site(mode, i) for i in range(n)])
            ham = ham - weight / (2 * n) * (total @ total)
        energies, vectors = np.linalg.eigh(ham)
        boltz = np.exp(-beta * (energies - energies[0]))
        rho = (vectors * (boltz / boltz.sum())) @ vectors.conj().T
        return rho, ham, site

    def exact_expectation(self, factors: Dict[int, Any], beta: float) -> float:
        r"""Return the exact thermal average of a product operator (small :math:`N`).

        Parameters
        ----------
        factors : dict
            Maps the site (0 to :math:`N-1`) to the local operator at that site.
        beta : float
            Inverse temperature.

        Returns
        -------
        float
            The real part of :math:`\mathrm{tr}[\rho\prod_iA_i]`.

        Raises
        ------
        ValueError
            If :math:`d^N` is larger than 4096.
        """
        if self.dim**self.n_sites > 2**12:
            raise ValueError("The Hilbert space is too large for the dense reference.")
        rho, _, site = self._dense_state(beta)
        total = np.eye(self.dim**self.n_sites, dtype=complex)
        for index, matrix in factors.items():
            total = total @ site(_as_matrix(matrix), index)
        return float(np.trace(rho @ total).real)

    def exact_energy(self, beta: float) -> float:
        r"""Return the exact thermal energy (small :math:`N`).

        Parameters
        ----------
        beta : float
            Inverse temperature.

        Returns
        -------
        float
        """
        rho, ham, _ = self._dense_state(beta)
        return float(np.trace(rho @ ham).real)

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

        ham = np.add.reduce([site(self.h0, i) for i in range(n)])
        for mode, weight in zip(self.modes, self.weights):
            total = np.add.reduce([site(mode, i) for i in range(n)])
            ham = ham - weight / (2 * n) * (total @ total)
        energies = np.linalg.eigvalsh(ham)
        shifted = -beta * (energies - energies[0])
        return float(-beta * energies[0] + np.log(np.exp(shifted).sum()))
