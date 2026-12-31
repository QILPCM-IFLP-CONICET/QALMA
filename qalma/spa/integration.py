"""Integration of the static fields of the SPA: quadrature, saddle point and Metropolis.

:class:`SPAIntegrator` is the part of the SPA that does not depend on the
geometry of the system. The classes that describe a system (see
:class:`~qalma.spa.lattice.SPALattice`) provide the integrand
:math:`W(x)` (``log_weight``) and the hooks that give the scales of the
fields, and inherit the methods that integrate it.
"""

from __future__ import annotations

import math
import warnings
from typing import Dict, Optional, Tuple

import numpy as np
from scipy import optimize

from qalma.spa.results import (
    BREAKDOWN_TOLERANCE,
    DEGENERACY_TOLERANCE,
    MAX_GRID_FIELDS,
    MAX_SADDLE_CANDIDATES,
    SPABreakdownWarning,
    SPAResult,
    SPASamples,
)

__all__ = ["SPAIntegrator"]


class SPAIntegrator:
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
        self._warn_if_multiplet_is_cut(count)
        return count

    def _cut_multiplet(self, count: int) -> Optional[Tuple[int, int]]:
        """Return the modes ``(first, last)`` of the multiplet that ``count`` cuts.

        A multiplet is a set of attractive modes of the same weight. It is cut
        when the last integrated mode and the first one that is not have the
        same weight. The modes are sorted by decreasing weight, so the
        multiplet is the range ``first:last``. Returns None if no multiplet is
        cut.
        """
        if not 0 < count < self.n_fields:
            return None
        weights = self.weights[: self.n_fields]
        same = np.abs(weights - weights[count - 1]) <= DEGENERACY_TOLERANCE * weights[0]
        if not same[count]:
            return None
        indices = np.flatnonzero(same)
        return int(indices[0]), int(indices[-1]) + 1

    def _warn_if_multiplet_is_cut(self, count: int) -> None:
        """Warn if integrating ``count`` fields takes only part of a multiplet."""
        cut = self._cut_multiplet(count)
        if cut is None:
            return
        first, last = cut
        options = [f"`numfields={last}` (the whole multiplet"]
        if last > MAX_GRID_FIELDS:
            options[
                0
            ] += f", more than {MAX_GRID_FIELDS} fields: use the Metropolis sampling"
        options[0] += ")"
        if first > 0:
            options.append(f"`numfields={first}` (the modes of larger weight only)")
        warnings.warn(
            f"`numfields={count}` integrates {count - first} of the {last - first} "
            f"attractive modes of weight {self.weights[first]:.6g}, which are "
            "degenerate: which of them are integrated is arbitrary (it depends on "
            "the basis that the diagonalization returns), the result breaks the "
            "symmetry of the multiplet, and the correlations obtained by "
            "differentiating with respect to a coupling can be wrong. Use "
            + " or ".join(options)
            + ".",
            UserWarning,
            stacklevel=3,
        )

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
            the attractive modes. If it takes only part of a multiplet of
            modes of the same weight, which of them are integrated is
            arbitrary and a warning is issued.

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

    def _chunk_limit(self, chunk: int) -> int:
        """Largest number of points evaluated together (memory bound)."""
        return chunk

    def _quadrature(
        self, beta: float, rpa: bool, points: int, chunk: int, count: int
    ) -> Tuple[float, float, int, float]:
        """Sum the integrand on the grid.

        Returns ``ln Z``, the fraction of the SPA weight in the points where the
        RPA is not valid (where the integrand is the one of the SPA), the number
        of points and the ratio of the step to the width of the Gaussian.
        """
        grid, cell, resolution = self._grid(beta, points, count)
        chunk = self._chunk_limit(chunk)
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
        chunk = self._chunk_limit(chunk)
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
