r"""
Entropy and free energy of the :math:`SU(2)`-restored product states.

Let :math:`\sigma=\bigotimes_i\rho_i` be a product state of :math:`N`
spin-1/2 sites (for instance, a mean-field state), and
:math:`\sigma_{\rm SR}=\int dg\,U(g)\sigma U(g)^\dagger` the state obtained
by restoring the :math:`SU(2)` symmetry of the total spin (see
:func:`~qalma.projections.symmetries.project_su2`). If the generator
:math:`K=\beta H` of the Gibbs state is invariant under :math:`SU(2)`, then
:math:`{\rm Tr}[\sigma_{\rm SR}K]={\rm Tr}[\sigma K]`, and the only change in
the variational free energy comes from the entropy,

.. math::

    F[\sigma_{\rm SR}] = F[\sigma] - \Delta S,\qquad
    \Delta S = S(\sigma_{\rm SR}) - S(\sigma) \ge 0 .

:math:`\Delta S` is the Holevo information of the ensemble of rotated states.
It depends only on the set of local states :math:`\{\rho_i\}`, not on the
lattice. For a state that breaks the symmetry with an orbit of dimension
:math:`D` (:math:`D=2` for a collinear state, as a Néel state; :math:`D=3`
otherwise), it grows only logarithmically with the size,

.. math::

    \Delta S \simeq \frac{D}{2}\ln x + c + \frac{b}{x},

where ``x`` is the geometric mean of the non-zero eigenvalues of the quantum
Fisher information matrix of the rotations, see :func:`su2_orbit_scale`. For
a state with a polarization :math:`p` per site, :math:`x\sim N p^2`.

Algorithm
---------
In the sector of total spin :math:`J` the Hilbert space is
:math:`V_J\otimes M_J`, with :math:`V_J` the multiplet and :math:`M_J` the
multiplicity space, of dimension :math:`n_J`. Then

.. math::

    \sigma_{\rm SR}=\bigoplus_J \frac{\mathbb{1}_{2J+1}}{2J+1}\otimes\tau_J,
    \qquad \tau_J=\sum_m B_m^\dagger\,\sigma\,B_m,

with :math:`B_m` the orthonormal states :math:`|\alpha,J,m\rangle`. The
highest-weight states :math:`B_J` are the kernel of :math:`S^+` in the sector
of :math:`S^z=J`, and the others follow from :math:`S^-`. With
:math:`f_J=\ln\tau_J-\ln(2J+1)+K_J`, :math:`K_J=B_J^\dagger K B_J`,

.. math::

    F[\sigma_{\rm SR}]=\sum_J{\rm Tr}[\tau_J f_J],\quad
    {\rm Var}=\sum_J{\rm Tr}[\tau_J f_J^2]-F^2,\quad
    \ln Z=\ln\sum_J(2J+1){\rm Tr}\,e^{-K_J}.

Only blocks of fixed :math:`S^z` are used, and the exact :math:`\ln Z` is
obtained without diagonalising the full :math:`2^N\times2^N` matrix. The cost
is dominated by blocks of dimension :math:`\binom{N}{N/2}`: the module is
meant for :math:`N\lesssim 14` (the default limit is 14 sites), and it is
used to calibrate the extrapolation of :math:`\Delta S` to larger systems.
"""

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.linalg import null_space

from qalma.operators import Operator

__all__ = [
    "SU2RestoredStatistics",
    "su2_orbit_scale",
    "su2_restored_entropy",
    "su2_restored_statistics",
]

_MAX_SITES = 14


@dataclass(frozen=True)
class SU2RestoredStatistics:
    """Statistics of an SU(2)-restored product state.

    Attributes
    ----------
    entropy : float
        Von Neumann entropy of :math:`\\sigma_{\\rm SR}`.
    entropy_gain : float
        :math:`\\Delta S=S(\\sigma_{\\rm SR})-S(\\sigma)\\ge0`.
    free_energy : float
        :math:`F[\\sigma_{\\rm SR}]={\\rm Tr}[\\sigma_{\\rm SR}(\\ln\\sigma_{\\rm SR}+K)]`.
    variance : float
        :math:`{\\rm Var}_{\\sigma_{\\rm SR}}(\\ln\\sigma_{\\rm SR}+K)`.
    log_z : float
        Exact :math:`\\ln{\\rm Tr}\\,e^{-K}`.
    free_energy_infinity : float
        :math:`F[\\mathbb{1}/d]={\\rm Tr}[K]/d-N\\ln2`.
    relative_entropy : float
        :math:`S(\\sigma_{\\rm SR}\\|\\rho)=F[\\sigma_{\\rm SR}]+\\ln Z`.
    weights : dict
        Probability :math:`p_J` of each total spin :math:`J` in :math:`\\sigma`.
    """

    entropy: float
    entropy_gain: float
    free_energy: float
    variance: float
    log_z: float
    free_energy_infinity: float
    relative_entropy: float
    weights: Dict[float, float]


class _Sectors:
    """Blocks of fixed :math:`S^z` of ``N`` qubits (``k`` = number of spins down)."""

    def __init__(self, num_sites: int):
        self.num_sites = num_sites
        indices = np.arange(2**num_sites)
        shifts = num_sites - 1 - np.arange(num_sites)
        self.bits = ((indices[:, None] >> shifts[None, :]) & 1).astype(np.int8)
        self.population = self.bits.sum(axis=1)
        self.indices = [np.where(self.population == k)[0] for k in range(num_sites + 1)]
        self.position = np.empty(2**num_sites, dtype=np.int64)
        for sector in self.indices:
            self.position[sector] = np.arange(len(sector))
        self._splus: Dict[int, sp.csr_matrix] = {}

    def splus(self, k: int) -> sp.csr_matrix:
        """Block of :math:`S^+` from the sector ``k`` to the sector ``k-1``."""
        if k not in self._splus:
            n = self.num_sites
            source = self.indices[k]
            rows, cols = [], []
            for site in range(n):
                flipped = self.bits[source, site] == 1
                target = source[flipped] - (1 << (n - 1 - site))
                rows.append(self.position[target])
                cols.append(np.where(flipped)[0])
            row, col = np.concatenate(rows), np.concatenate(cols)
            self._splus[k] = sp.csr_matrix(
                (np.ones(len(row)), (row, col)),
                shape=(len(self.indices[k - 1]), len(source)),
            )
        return self._splus[k]

    def full_splus(self) -> sp.csr_matrix:
        """:math:`S^+` as a sparse matrix of the full space."""
        dim = 2**self.num_sites
        parts = []
        for k in range(1, self.num_sites + 1):
            block = self.splus(k).tocoo()
            parts.append(
                (
                    self.indices[k - 1][block.row],
                    self.indices[k][block.col],
                    block.data,
                )
            )
        rows, cols, data = (np.concatenate(x) for x in zip(*parts))
        return sp.csr_matrix((data, (rows, cols)), shape=(dim, dim))

    def product_block(self, factors: List[np.ndarray], k: int) -> np.ndarray:
        """Block of fixed ``k`` of the product of the 2x2 ``factors``."""
        bits = self.bits[self.indices[k]]
        size = len(bits)
        block = np.ones((size, size), dtype=complex)
        for site, factor in enumerate(factors):
            block *= factor[bits[:, site][:, None], bits[:, site][None, :]]
        return block


def _entropy(spectrum: np.ndarray) -> float:
    spectrum = spectrum[spectrum > 1e-300]
    return float(-(spectrum * np.log(spectrum)).sum())


def _local_states(
    sigma: Operator, sites: Tuple[str, ...], max_sites: int
) -> List[np.ndarray]:
    """The 2x2 local states of a product state of spin-1/2 sites."""
    if len(sites) > max_sites:
        raise ValueError(
            f"{len(sites)} sites exceed the limit max_sites={max_sites} of "
            "the exact SU(2) sector decomposition."
        )
    system = sigma.system
    if any(system.dimensions[site] != 2 for site in sites):
        raise ValueError("Only systems of spin-1/2 sites are supported.")
    return [
        sigma.partial_trace(frozenset({site}))
        .to_qutip_operator()
        .to_qutip((site,))
        .full()
        for site in sites
    ]


def _sorted_sites(sigma: Operator) -> Tuple[str, ...]:
    import re

    def key(name):
        return [int(t) if t.isdigit() else t for t in re.findall(r"\d+|\D+", name)]

    return tuple(sorted(sigma.system.sites, key=key))


def _local_spin_matrices(
    sigma: Operator, site: str, op_names: Tuple[str, str, str]
) -> List[np.ndarray]:
    """The matrices of the spin operators ``op_names`` on a single site."""
    system = sigma.system
    try:
        gens = [
            system.site_operator(name, site).to_qutip((site,)).full()
            for name in op_names
        ]
    except (TypeError, KeyError, ValueError) as exc:
        raise ValueError(
            f"{op_names} are not valid local operator names for the site {site}."
        ) from exc
    s_x, s_y, s_z = gens
    if float(np.linalg.norm(s_y @ s_z - s_z @ s_y - 1j * s_x)) > 1e-8 * max(
        1.0, float(np.linalg.norm(s_x))
    ):
        raise ValueError(f"The operators {op_names} do not satisfy [Sy, Sz]=i Sx.")
    return gens


def _quantum_fisher_matrix(rho: np.ndarray, gens: List[np.ndarray]) -> np.ndarray:
    r"""SLD quantum Fisher information matrix of ``rho`` for the generators."""
    probs, vecs = np.linalg.eigh(rho)
    probs = np.clip(probs, 0.0, None)
    total = probs[:, None] + probs[None, :]
    safe = np.where(total > 1e-14, total, 1.0)
    weights = np.where(
        total > 1e-14, 2.0 * (probs[:, None] - probs[None, :]) ** 2 / safe, 0.0
    )
    rotated = np.array([vecs.conj().T @ gen @ vecs for gen in gens])
    return np.real(np.einsum("ij,aij,bji->ab", weights, rotated, rotated))


def su2_orbit_scale(
    sigma: Operator, op_names: Tuple[str, str, str] = ("Sx", "Sy", "Sz")
) -> Tuple[int, float]:
    r"""
    Dimension of the :math:`SU(2)` orbit and scale of a product state.

    For a product state :math:`\sigma=\bigotimes_i\rho_i`, the quantum Fisher
    information matrix of the rotations generated by the total spin
    :math:`\vec S=\sum_i\vec S_i` is the sum over the sites of the
    (symmetric logarithmic derivative) quantum Fisher information of each local
    state,

    .. math::

        F_{ab}=\sum_i 2\sum_{\lambda\mu}
        \frac{(p_\lambda-p_\mu)^2}{p_\lambda+p_\mu}\,
        {\rm Re}\,\langle\lambda|S^a_i|\mu\rangle
        \langle\mu|S^b_i|\lambda\rangle ,

    where :math:`\rho_i=\sum_\lambda p_\lambda|\lambda\rangle\langle\lambda|`.
    For pure states, it is :math:`4\,{\rm Cov}(S^a,S^b)`; for spin-1/2 sites,
    :math:`\sum_i(|\vec r_i|^2\delta_{ab}-r_{i,a}r_{i,b})` in terms of the
    Bloch vectors. For higher spins the dipole moment is not enough: for
    instance the polar state :math:`|m=0\rangle` of a spin 1 has no
    magnetization, but a non-zero Fisher information.

    The number :math:`D` of non-zero eigenvalues of :math:`F` is the dimension
    of the orbit of the state under the rotations, and ``x`` is the geometric
    mean of those eigenvalues. The entropy gain of the symmetry restoration
    grows as :math:`(D/2)\ln x`, with a constant that depends on the state
    (for instance, on the discrete part of its stabiliser, which reduces the
    volume of the orbit).

    Parameters
    ----------
    sigma : Operator
        A product state. Each site can have any spin.
    op_names : tuple of str, optional
        The names of the local operators :math:`S^x, S^y, S^z` that generate
        the rotations. The default is ``("Sx", "Sy", "Sz")``.

    Returns
    -------
    D : int
        Dimension of the orbit (0 if the state is already invariant).
    x : float
        Geometric mean of the non-zero eigenvalues (``nan`` if ``D==0``).
    """
    sites = _sorted_sites(sigma)
    fisher = np.zeros((3, 3))
    for site in sites:
        rho = (
            sigma.partial_trace(frozenset({site}))
            .to_qutip_operator()
            .to_qutip((site,))
            .full()
        )
        fisher += _quantum_fisher_matrix(
            rho, _local_spin_matrices(sigma, site, op_names)
        )
    eigs = np.linalg.eigvalsh(fisher)[::-1]
    nonzero = eigs[eigs > 1e-6 * max(eigs.max(), 1e-12)]
    if len(nonzero) == 0:
        return 0, math.nan
    return len(nonzero), float(np.exp(np.mean(np.log(nonzero))))


def su2_restored_entropy(
    sigma: Operator, max_sites: int = _MAX_SITES
) -> Tuple[float, float, Dict[float, float]]:
    r"""
    Entropy of the :math:`SU(2)`-restored version of a product state.

    Parameters
    ----------
    sigma : Operator
        A product state of spin-1/2 sites.
    max_sites : int, optional
        Largest number of sites accepted. The default is 14.

    Returns
    -------
    entropy : float
        :math:`S(\sigma_{\rm SR})`.
    entropy_gain : float
        :math:`\Delta S=S(\sigma_{\rm SR})-S(\sigma)`.
    weights : dict
        The probability :math:`p_J` of each total spin :math:`J`.
    """
    sites = _sorted_sites(sigma)
    rhos = _local_states(sigma, sites, max_sites)
    result = _restored(rhos, None)
    entropy_mf = sum(_entropy(np.linalg.eigvalsh(rho)) for rho in rhos)
    return result["entropy"], result["entropy"] - entropy_mf, result["weights"]


def su2_restored_statistics(
    sigma: Operator, k: Operator, max_sites: int = _MAX_SITES
) -> SU2RestoredStatistics:
    r"""
    Free energy, variance and entropy of the :math:`SU(2)`-restored state.

    The generator ``k`` must be invariant under :math:`SU(2)`
    (:math:`[k,\vec S]=0`), for instance an isotropic Heisenberg exchange plus
    scalar chirality terms, without external field.

    Parameters
    ----------
    sigma : Operator
        A product state of spin-1/2 sites.
    k : Operator
        The generator :math:`\beta H` of the Gibbs state.
    max_sites : int, optional
        Largest number of sites accepted. The default is 14.

    Returns
    -------
    SU2RestoredStatistics
        The statistics. The T-score of the restored state is
        ``N * variance / (free_energy - free_energy_infinity)**2``.

    Raises
    ------
    ValueError
        If ``k`` is not invariant, the system has more than ``max_sites`` sites
        or the sites are not spin-1/2.
    """
    sites = _sorted_sites(sigma)
    rhos = _local_states(sigma, sites, max_sites)
    k_sparse = k.to_qutip(sites).data_as("csr_matrix")
    result = _restored(rhos, k_sparse)
    entropy_mf = sum(_entropy(np.linalg.eigvalsh(rho)) for rho in rhos)
    return SU2RestoredStatistics(
        entropy=result["entropy"],
        entropy_gain=result["entropy"] - entropy_mf,
        free_energy=result["free_energy"],
        variance=result["variance"],
        log_z=result["log_z"],
        free_energy_infinity=result["free_energy_infinity"],
        relative_entropy=result["free_energy"] + result["log_z"],
        weights=result["weights"],
    )


def _check_invariance(sectors: _Sectors, k_sparse: sp.spmatrix) -> None:
    splus = sectors.full_splus()
    commutator = k_sparse @ splus - splus @ k_sparse
    different_sz = k_sparse.multiply(
        sectors.population[:, None] != sectors.population[None, :]
    )
    err = max(
        abs(commutator).max() if commutator.nnz else 0.0,
        abs(different_sz).max() if different_sz.nnz else 0.0,
    )
    if err > 1e-8 * max(1.0, abs(k_sparse).max()):
        raise ValueError(
            f"The generator is not invariant under SU(2) (error {err:.2e})."
        )


def _restored(rhos: List[np.ndarray], k_sparse: Optional[sp.spmatrix]) -> dict:
    """Sector decomposition. If ``k_sparse`` is None, only the entropy."""
    num_sites = len(rhos)
    sectors = _Sectors(num_sites)
    if k_sparse is not None:
        _check_invariance(sectors, k_sparse)
    cache: Dict[int, np.ndarray] = {}

    def rho_block(k: int) -> np.ndarray:
        if k not in cache:
            cache[k] = sectors.product_block(rhos, k)
        return cache[k]

    entropy = free_energy = second_moment = trace_k = 0.0
    weights: Dict[float, float] = {}
    z_terms = []
    for k in range(num_sites // 2 + 1):
        two_j = num_sites - 2 * k
        highest = (
            np.eye(len(sectors.indices[0]))
            if k == 0
            else null_space(sectors.splus(k).toarray())
        )
        tau = np.zeros((highest.shape[1],) * 2, dtype=complex)
        basis = highest.astype(complex)
        for p in range(two_j + 1):
            tau += basis.conj().T @ (rho_block(k + p) @ basis)
            if p < two_j:
                basis = (sectors.splus(k + p + 1).T @ basis) / math.sqrt(
                    (two_j - p) * (p + 1)
                )
        tau = 0.5 * (tau + tau.conj().T)
        spectrum, vectors = np.linalg.eigh(tau)
        weight = float(spectrum.sum())
        weights[two_j / 2] = weight
        dim = two_j + 1
        entropy += _entropy(spectrum) + weight * math.log(dim)
        if k_sparse is None:
            continue
        block = k_sparse[sectors.indices[k]][:, sectors.indices[k]]
        k_j = highest.conj().T @ (block @ highest)
        k_j = 0.5 * (k_j + k_j.conj().T)
        log_tau = np.where(
            spectrum > 1e-300, np.log(np.clip(spectrum, 1e-300, None)), 0.0
        ) - math.log(dim)
        f_j = vectors.conj().T @ k_j @ vectors + np.diag(log_tau)
        free_energy += float(np.real((spectrum * np.diag(f_j)).sum()))
        second_moment += float(
            np.real((spectrum * np.einsum("ij,ji->i", f_j, f_j)).sum())
        )
        z_terms.append((dim, np.linalg.eigvalsh(k_j)))
        trace_k += dim * float(np.real(np.trace(k_j)))
    result = dict(entropy=entropy, weights=weights)
    if k_sparse is not None:
        e_min = min(ev.min() for _, ev in z_terms)
        z = sum(dim * np.exp(-(ev - e_min)).sum() for dim, ev in z_terms)
        result.update(
            free_energy=free_energy,
            variance=second_moment - free_energy**2,
            log_z=float(np.log(z) + (-e_min)),
            free_energy_infinity=trace_k / 2**num_sites - num_sites * math.log(2),
        )
    return result
