r"""Ewald summation of the Coulomb and dipolar kernels in a 3D periodic cell.

The lattice sums over the images of a pair of sites,

.. math::

    \phi(\delta)=\sum_{n}\frac{1}{|\delta+n\cdot P|}\;,\qquad
    T_{ab}(\delta)=\sum_{n}\partial_a\partial_b\frac{1}{|\delta+n\cdot P|}\;,

with the period vectors :math:`P`, are computed as a screened sum in real
space plus a sum in reciprocal space (the Gaussian width ``alpha`` is chosen
so that both converge to about 1e-13).

* The Coulomb sum :math:`\phi` has a uniform neutralizing background: its
  average over the cell is zero. It does not depend on ``alpha``.
* The dipolar sum is conditionally convergent. ``surface="tinfoil"``
  (default) omits the term :math:`k=0`, as for a cell surrounded by a metal.
  ``surface="vacuum"`` corresponds to the sum over spheres of growing radius
  with vacuum outside: :math:`T_{ab}\to T_{ab}-\tfrac{4\pi}{3V}\delta_{ab}`,
  which makes :math:`T` traceless.

The ``self`` kernels are the sums over the images of a site with itself,
:math:`n\neq 0`.
"""

import itertools
from typing import Dict, Tuple

import numpy as np
from scipy.special import erfc

#: erfc(ACCURACY) and exp(-ACCURACY**2) are negligible
_ACCURACY = 6.0
_CHUNK = 64


class EwaldSummation:
    """Lattice sums of ``1/r`` and of its second derivatives for a 3D cell."""

    def __init__(self, periods: np.ndarray, surface: str = "tinfoil"):
        periods = np.asarray(periods, dtype=float)
        if periods.shape != (3, 3):
            raise NotImplementedError(
                "The Ewald summation requires three periodic directions."
            )
        if surface not in ("tinfoil", "vacuum"):
            raise ValueError(f"Unknown surface condition <<{surface}>>.")
        self.periods = periods
        self.surface = surface
        self.volume = abs(np.linalg.det(periods))
        if self.volume < 1e-12:
            raise ValueError("The periods of the lattice are not independent.")
        self._inverse = np.linalg.inv(periods)
        lengths = np.linalg.norm(periods, axis=1)
        self.alpha = 3.0 / lengths.min()
        self._real_cut = _ACCURACY / self.alpha
        self._shifts = self._real_shifts(lengths)
        self._kvecs, self._kweights = self._reciprocal()
        self._cache: Dict[tuple, Tuple[float, np.ndarray]] = {}
        self._self: Tuple[float, np.ndarray] | None = None

    def _real_shifts(self, lengths) -> np.ndarray:
        """Integer combinations of periods that can be within the real cutoff."""
        reach = self._real_cut + 0.5 * lengths.sum()
        bounds = np.floor(reach * np.linalg.norm(self._inverse, axis=0)).astype(int) + 1
        grid = np.array(list(itertools.product(*(range(-b, b + 1) for b in bounds))))
        return grid @ self.periods

    def _reciprocal(self):
        """Nonzero reciprocal vectors with a non-negligible weight."""
        recip = 2 * np.pi * self._inverse.T
        cut = 2 * self.alpha * _ACCURACY
        bounds = np.floor(cut * np.linalg.norm(self.periods, axis=1) / (2 * np.pi))
        grid = np.array(
            list(itertools.product(*(range(-int(b), int(b) + 1) for b in bounds)))
        )
        kvecs = grid @ recip
        k2 = (kvecs**2).sum(axis=1)
        keep = (k2 > 1e-12) & (k2 <= cut**2)
        kvecs, k2 = kvecs[keep], k2[keep]
        weights = 4 * np.pi / self.volume * np.exp(-k2 / (4 * self.alpha**2)) / k2
        return kvecs, weights

    # ------------------------------------------------------------------
    def _sums(self, deltas: np.ndarray, skip_origin: bool = False):
        """Potential and tensor at the displacements ``deltas`` (M, 3)."""
        alpha = self.alpha
        phi = np.zeros(len(deltas))
        tensor = np.zeros((len(deltas), 3, 3))
        eye = np.eye(3)
        for start in range(0, len(deltas), _CHUNK):
            block = deltas[start : start + _CHUNK]
            # real space
            x = block[:, None, :] + self._shifts[None, :, :]
            r = np.linalg.norm(x, axis=2)
            mask = (r < self._real_cut) & (r > 1e-9)
            if not skip_origin and np.any(r < 1e-9):
                raise ValueError("Two sites are at the same place.")
            r = np.where(mask, r, 1.0)
            gauss = (2 * alpha / np.sqrt(np.pi)) * np.exp(-((alpha * r) ** 2))
            g, g1, g2 = erfc(alpha * r), -gauss, 2 * alpha**2 * r * gauss
            f0 = g / r
            f1 = g1 / r - g / r**2
            f2 = g2 / r - 2 * g1 / r**2 + 2 * g / r**3
            n = x / r[:, :, None]
            coeff = np.where(mask, f2 - f1 / r, 0.0)
            diag = np.where(mask, f1 / r, 0.0)
            phi_block = np.where(mask, f0, 0.0).sum(axis=1)
            t_block = np.einsum("mk,mka,mkb->mab", coeff, n, n)
            t_block += diag.sum(axis=1)[:, None, None] * eye
            # reciprocal space
            cos = np.cos(block @ self._kvecs.T)
            weighted = cos * self._kweights[None, :]
            phi_block += weighted.sum(axis=1)
            t_block -= np.einsum("mk,ka,kb->mab", weighted, self._kvecs, self._kvecs)
            phi[start : start + _CHUNK] = phi_block
            tensor[start : start + _CHUNK] = t_block
        phi -= np.pi / (self.volume * alpha**2)
        if self.surface == "vacuum":
            tensor -= 4 * np.pi / (3 * self.volume) * np.eye(3)
        return phi, tensor

    def pair(self, delta: np.ndarray) -> Tuple[float, np.ndarray]:
        """``phi`` and ``T`` for two different sites at the displacement ``delta``."""
        fractional = np.asarray(delta, dtype=float) @ self._inverse
        reduced = fractional - np.round(fractional)
        key = tuple((np.round(reduced, 7) + 0.0).tolist())
        if key not in self._cache:
            if np.abs(reduced).max() < 1e-9:
                raise ValueError("Two sites are at the same place.")
            phi, tensor = self._sums((reduced @ self.periods)[None, :])
            self._cache[key] = (float(phi[0]), tensor[0])
        return self._cache[key]

    def self_image(self) -> Tuple[float, np.ndarray]:
        """Sum over the images of a site with itself (without the site)."""
        if self._self is None:
            phi, tensor = self._sums(np.zeros((1, 3)), skip_origin=True)
            alpha = self.alpha
            # The term n=0 of the real-space sum, without the pole 1/r:
            # -erf(alpha r)/r, whose limit and second derivatives are finite.
            phi0 = float(phi[0]) - 2 * alpha / np.sqrt(np.pi)
            tensor0 = tensor[0] + 4 * alpha**3 / (3 * np.sqrt(np.pi)) * np.eye(3)
            self._self = (phi0, tensor0)
        return self._self
