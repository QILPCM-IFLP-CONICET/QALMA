r"""Reader of the result files of ALPS 2.x.

The applications of ALPS 2.x write their results to the HDF5 file
``<job>.task<i>.out.h5`` of each task (the ``.out.xml`` file only repeats the
parameters and the state of the run). This module reads two layouts, which
were checked against the files written by ALPS 2.3.0:

* Monte Carlo applications (``dirloop_sse``, ``loop``, ``worm``, ...):
  ``simulation/results/<observable>/`` with the datasets ``count``,
  ``mean/value``, ``mean/error``, ``mean/error_convergence``,
  ``tau/value``, ``variance/value``, ``sum``, ``sum2`` and the group
  ``timeseries``.
* Exact diagonalization (``fulldiag``, ``sparsediag``):
  ``spectrum/sectors/<n>/energies`` and
  ``spectrum/sectors/<n>/quantumnumbers/<name>``.

Both have ``parameters/<name>``. For example, to compare a run with the
exact value:

.. code-block:: python

    from qalma.io.alps_results import read_alps_results

    results = read_alps_results("run/heisenberg.task1.out.h5")
    energy = results["Energy"]
    print(energy.mean, "+-", energy.error)

The names and conventions of the observables are the ones of ALPS: for
instance ``Energy`` is the total energy (``Energy Density`` is the energy per
site), and ``Susceptibility`` is :math:`\beta\langle M^2\rangle/N`. The
times of autocorrelation (``tau``) can be NaN.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import h5py
import numpy as np

__all__ = [
    "AlpsObservable",
    "AlpsResults",
    "AlpsSector",
    "read_alps_results",
    "spectrum_thermodynamics",
]


def _plain(value: Any) -> Any:
    """Convert a value read from HDF5 to a plain Python or NumPy object."""
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.ndarray):
        if value.dtype.kind in "SO":
            decoded = [_plain(item) for item in value.ravel()]
            return decoded[0] if value.ndim == 0 else decoded
        return value[()] if value.ndim == 0 else value
    if isinstance(value, np.generic):
        return value.item()
    return value


def _dataset(group: h5py.Group, path: str) -> Optional[Any]:
    """Return the value of the dataset ``path`` of ``group``, or None."""
    if path not in group:
        return None
    return _plain(group[path][()])


@dataclass(frozen=True)
class AlpsObservable:
    """Estimate of an observable of a Monte Carlo run of ALPS."""

    #: Name of the observable, as in ALPS.
    name: str
    #: Mean (a float, or an array for observables with several components).
    mean: Any
    #: Statistical error of the mean, if the file has it.
    error: Optional[Any] = None
    #: Number of measurements.
    count: Optional[int] = None
    #: Time of autocorrelation, in units of measurements (can be NaN).
    tau: Optional[Any] = None
    #: Variance of the measurements.
    variance: Optional[Any] = None
    #: ``error_convergence`` flag of ALPS (0 if the error has converged).
    error_convergence: Optional[Any] = None

    def __str__(self) -> str:
        if self.error is None:
            return f"{self.name} = {self.mean}"
        return f"{self.name} = {self.mean} +- {self.error}"


@dataclass(frozen=True)
class AlpsSector:
    """Sector of the spectrum of a diagonalization of ALPS."""

    #: Index of the sector in the file.
    index: int
    #: Eigenvalues of the sector.
    energies: np.ndarray
    #: Quantum numbers of the sector (as the text that ALPS writes).
    quantum_numbers: Dict[str, str] = field(default_factory=dict)


@dataclass
class AlpsResults:
    """Contents of the result file of a task of ALPS 2.x."""

    #: Path of the file.
    path: str
    #: Parameters of the task, as ALPS stored them (text is decoded).
    parameters: Dict[str, Any] = field(default_factory=dict)
    #: Observables of a Monte Carlo run, by name.
    observables: Dict[str, AlpsObservable] = field(default_factory=dict)
    #: Sectors of the spectrum of an exact diagonalization.
    sectors: List[AlpsSector] = field(default_factory=list)

    def __getitem__(self, name: str) -> AlpsObservable:
        try:
            return self.observables[name]
        except KeyError:
            raise KeyError(
                f"There is no observable {name!r} in {self.path}. "
                f"It has: {sorted(self.observables)}."
            ) from None

    def __contains__(self, name: object) -> bool:
        return name in self.observables

    @property
    def average_sign(self) -> Optional[AlpsObservable]:
        """The average sign of a Monte Carlo run with a sign problem, or None.

        The applications of ALPS measure the observable ``Sign`` (and the
        products ``Sign * <observable>``) when the Hamiltonian has a sign
        problem. The error of the observables grows as the average sign
        decreases. A sign that is not close to zero can still cost much more
        than its inverse, because of the autocorrelation (see ``tau``). A
        sign of exactly 1 in a model that has a sign problem
        (:func:`qalma.io.alps_sign.check_sign_problem`) is not good news: the
        sampling may have missed the configurations of negative sign and the
        results, with their small errors, can be wrong.
        """
        return self.observables.get("Sign")

    @property
    def energies(self) -> np.ndarray:
        """All the eigenvalues of the spectrum, sorted (empty if not a spectrum)."""
        if not self.sectors:
            return np.empty(0)
        return np.sort(np.concatenate([sector.energies for sector in self.sectors]))

    def thermodynamics(self, temperature: float) -> Dict[str, float]:
        """Thermodynamic quantities of the spectrum (see :func:`spectrum_thermodynamics`)."""
        if not self.sectors:
            raise ValueError(f"The file {self.path} has no spectrum.")
        return spectrum_thermodynamics(self.energies, temperature)


def spectrum_thermodynamics(
    energies: Union[Sequence[float], np.ndarray], temperature: float
) -> Dict[str, float]:
    r"""Thermodynamics of a system from its energy levels (:math:`k_B = 1`).

    Parameters
    ----------
    energies : array
        All the eigenvalues of the Hamiltonian.
    temperature : float
        Temperature, positive.

    Returns
    -------
    dict
        ``"partition_function"`` (relative to the ground state, that is,
        :math:`\sum_n e^{-\beta (E_n - E_0)}`),
        ``"free_energy"`` (:math:`F = -T\ln Z`), ``"energy"``
        (:math:`\langle H\rangle`), ``"entropy"`` and
        ``"specific_heat"`` (:math:`C = \beta^2 \mathrm{Var}(H)`), all total
        (not per site).
    """
    if temperature <= 0:
        raise ValueError(f"The temperature must be positive. Got {temperature}.")
    levels = np.asarray(energies, dtype=float)
    ground = levels.min()
    beta = 1.0 / temperature
    weights = np.exp(-beta * (levels - ground))
    z_rel = weights.sum()
    probabilities = weights / z_rel
    energy = float(np.dot(probabilities, levels))
    variance = float(np.dot(probabilities, (levels - energy) ** 2))
    free_energy = float(ground - temperature * np.log(z_rel))
    return {
        "partition_function": float(z_rel),
        "free_energy": free_energy,
        "energy": energy,
        "entropy": (energy - free_energy) / temperature,
        "specific_heat": beta * beta * variance,
    }


def _read_observable(name: str, group: h5py.Group) -> AlpsObservable:
    count = _dataset(group, "count")
    return AlpsObservable(
        name=name,
        mean=_dataset(group, "mean/value"),
        error=_dataset(group, "mean/error"),
        count=None if count is None else int(count),
        tau=_dataset(group, "tau/value"),
        variance=_dataset(group, "variance/value"),
        error_convergence=_dataset(group, "mean/error_convergence"),
    )


def _read_sectors(group: h5py.Group) -> List[AlpsSector]:
    sectors = []
    for key in sorted(group, key=int):
        sector = group[key]
        numbers = {}
        if "quantumnumbers" in sector:
            for name, dataset in sector["quantumnumbers"].items():
                numbers[name] = str(_plain(dataset[()]))
        sectors.append(
            AlpsSector(
                index=int(key),
                energies=np.atleast_1d(np.asarray(sector["energies"][()], dtype=float)),
                quantum_numbers=numbers,
            )
        )
    return sectors


def read_alps_results(path: Union[str, os.PathLike]) -> AlpsResults:
    """Read the result file ``<job>.task<i>.out.h5`` of a task of ALPS 2.x.

    Parameters
    ----------
    path : str or path
        The HDF5 file.

    Returns
    -------
    AlpsResults
        The parameters, the observables (Monte Carlo) and the spectrum
        (diagonalization) that the file has. The time series are not read.

    Raises
    ------
    ValueError
        If the file does not look like a result file of ALPS.
    """
    path = os.fspath(path)
    with h5py.File(path, "r") as store:
        if "parameters" not in store:
            raise ValueError(
                f"{path} is not a result file of ALPS 2.x: it has no 'parameters'."
            )
        parameters: Mapping[str, Any] = {
            name: _plain(dataset[()]) for name, dataset in store["parameters"].items()
        }
        results = AlpsResults(path=path, parameters=dict(parameters))
        if "simulation/results" in store:
            for name, group in store["simulation/results"].items():
                results.observables[name] = _read_observable(name, group)
        if "spectrum/sectors" in store:
            results.sectors = _read_sectors(store["spectrum/sectors"])
        if not results.observables and not results.sectors:
            raise ValueError(
                f"{path} has neither 'simulation/results' nor 'spectrum/sectors'."
            )
    return results
