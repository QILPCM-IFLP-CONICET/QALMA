"""Reader of the result files of ALPS 2.x, on files written by ALPS 2.3.0."""

import os
import warnings

import h5py
import numpy as np
import pytest

from qalma.io.alps_results import (
    AlpsObservable,
    read_alps_results,
    spectrum_thermodynamics,
)
from qalma.model import build_system

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
FULLDIAG = os.path.join(DATA, "alps_fulldiag_chain6.task1.out.h5")
DIRLOOP = os.path.join(DATA, "alps_dirloop_sse_chain6.task1.out.h5")


@pytest.fixture(scope="module")
def exact_energies():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        system = build_system("chain lattice", "spin", L=6, J=1)
    matrix = system.global_operator("Hamiltonian").to_qutip().full()
    return np.linalg.eigvalsh(matrix)


def test_parameters_are_plain_python():
    results = read_alps_results(FULLDIAG)
    assert results.parameters["LATTICE"] == "chain lattice"
    assert results.parameters["MODEL"] == "spin"
    assert results.parameters["L"] == 6
    assert results.parameters["local_S"] == 0.5
    assert isinstance(results.parameters["L"], int)


def test_spectrum(exact_energies):
    results = read_alps_results(FULLDIAG)
    assert not results.observables
    assert len(results.sectors) == 6
    assert sum(len(s.energies) for s in results.sectors) == 64
    assert results.sectors[0].quantum_numbers == {"TOTAL_MOMENTUM": "0"}
    assert np.allclose(results.energies, np.sort(exact_energies), atol=1e-10)


def test_thermodynamics_of_the_spectrum(exact_energies):
    results = read_alps_results(FULLDIAG)
    temperature = 0.7
    beta = 1 / temperature
    weights = np.exp(-beta * exact_energies)
    z = weights.sum()
    energy = np.dot(weights, exact_energies) / z
    variance = np.dot(weights, exact_energies**2) / z - energy**2
    values = results.thermodynamics(temperature)
    assert values["energy"] == pytest.approx(energy, abs=1e-10)
    assert values["free_energy"] == pytest.approx(-temperature * np.log(z), abs=1e-10)
    assert values["specific_heat"] == pytest.approx(beta**2 * variance, abs=1e-10)
    assert values["entropy"] == pytest.approx(
        (energy + temperature * np.log(z)) / temperature, abs=1e-10
    )


def test_thermodynamics_limits():
    levels = np.array([-1.0, 0.0, 0.0, 2.0])
    cold = spectrum_thermodynamics(levels, 1e-3)
    assert cold["energy"] == pytest.approx(-1.0)
    assert cold["entropy"] == pytest.approx(0.0, abs=1e-6)
    hot = spectrum_thermodynamics(levels, 1e6)
    assert hot["entropy"] == pytest.approx(np.log(4), abs=1e-5)
    with pytest.raises(ValueError, match="positive"):
        spectrum_thermodynamics(levels, 0.0)


def test_monte_carlo_observables(exact_energies):
    results = read_alps_results(DIRLOOP)
    assert results.parameters["temperature"] == 10
    assert not results.sectors
    assert len(results.observables) == 23
    energy = results["Energy"]
    assert isinstance(energy, AlpsObservable)
    assert energy.count == 74954
    assert "Energy" in results
    assert "Nothing" not in results
    exact = spectrum_thermodynamics(exact_energies, 10.0)["energy"]
    # Compatible with the exact value at the temperature of the run.
    assert abs(energy.mean - exact) < 3 * energy.error
    assert energy.error == pytest.approx(0.0181, abs=1e-3)


def test_nan_and_zero_values_are_kept():
    results = read_alps_results(DIRLOOP)
    stiffness = results["Stiffness"]
    assert stiffness.mean == 0.0
    assert stiffness.error == 0.0
    assert np.isnan(stiffness.tau)


def test_missing_observable_lists_the_names():
    results = read_alps_results(DIRLOOP)
    with pytest.raises(KeyError, match="Magnetization"):
        results["Energi"]


def test_thermodynamics_needs_a_spectrum():
    with pytest.raises(ValueError, match="no spectrum"):
        read_alps_results(DIRLOOP).thermodynamics(1.0)
    assert read_alps_results(DIRLOOP).energies.size == 0


def test_files_that_are_not_results(tmp_path):
    path = tmp_path / "other.h5"
    with h5py.File(path, "w") as store:
        store.create_dataset("data", data=[1, 2, 3])
    with pytest.raises(ValueError, match="parameters"):
        read_alps_results(path)
    with h5py.File(path, "w") as store:
        store.create_dataset("parameters/L", data=3)
    with pytest.raises(ValueError, match="neither"):
        read_alps_results(path)


def test_vector_observables_and_missing_errors(tmp_path):
    path = tmp_path / "vector.h5"
    with h5py.File(path, "w") as store:
        store.create_dataset("parameters/L", data=3)
        group = store.create_group("simulation/results/Correlations")
        group.create_dataset("mean/value", data=np.array([1.0, 0.5, 0.25]))
        group.create_dataset("count", data=10)
    results = read_alps_results(path)
    obs = results["Correlations"]
    assert np.allclose(obs.mean, [1.0, 0.5, 0.25])
    assert obs.error is None
    assert obs.count == 10
    assert str(obs).startswith("Correlations = ")


def test_average_sign(tmp_path):
    assert read_alps_results(DIRLOOP).average_sign is None
    path = tmp_path / "sign.h5"
    with h5py.File(path, "w") as store:
        store.create_dataset("parameters/L", data=8)
        for name, mean in (("Sign", 0.05), ("Sign * Energy", -0.1), ("Energy", -2.0)):
            group = store.create_group(f"simulation/results/{name}")
            group.create_dataset("mean/value", data=mean)
            group.create_dataset("mean/error", data=0.01)
            group.create_dataset("count", data=1000)
    results = read_alps_results(path)
    assert results.average_sign.mean == pytest.approx(0.05)
    assert results.average_sign.error == pytest.approx(0.01)
    assert "Sign * Energy" in results
