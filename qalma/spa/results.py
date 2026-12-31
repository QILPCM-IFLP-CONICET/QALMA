"""Results, warnings and helpers shared by the modules of the SPA."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = ["SPABreakdownWarning", "SPAResult", "SPASamples"]

#: Largest number of integrated static fields on a grid.
MAX_GRID_FIELDS = 3

#: Number of maxima of the static integral that the saddle point refines.
MAX_SADDLE_CANDIDATES = 6

#: Fraction of the weight of the SPA integrand in the points where the RPA
#: breaks down above which the saddle point is used instead.
BREAKDOWN_TOLERANCE = 1e-3

#: Relative difference (to the largest weight) below which two modes are taken
#: as degenerate when ``numfields`` is checked against cutting a multiplet.
DEGENERACY_TOLERANCE = 1e-6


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
