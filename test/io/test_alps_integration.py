"""Run the exported jobs with ALPS 2.x and compare with QALMA.

These tests need the application ``fulldiag`` of ALPS 2.x, which is not a
dependency of QALMA (the conda-forge package ``alps=2.3.0`` requires Python
2.7, so it lives in its own environment). They are skipped if it is not found.
The directory of the executables is taken from the environment variable
``ALPS_BIN``, or else from the ``PATH``::

    ALPS_BIN=~/.mamba/envs/alps2.3cf/bin pytest test/io/test_alps_integration.py
"""

import os
import shutil
import subprocess
import warnings

import h5py
import numpy as np
import pytest

from qalma.io.alps import (
    alps_parameters,
    export_alps_job,
    export_alps_lattice_library,
    export_alps_model_library,
    write_alps_job,
)
from qalma.io.alps_results import spectrum_thermodynamics
from qalma.io.alps_run import run_alps_checksign, run_alps_job
from qalma.io.alps_sign import check_sign_problem
from qalma.model import build_system


def find_alps(name):
    """Return the path of an application of ALPS, or None."""
    directory = os.environ.get("ALPS_BIN")
    if directory:
        return shutil.which(name, path=os.path.expanduser(directory))
    return shutil.which(name)


FULLDIAG = find_alps("fulldiag")

pytestmark = pytest.mark.skipif(
    FULLDIAG is None,
    reason="the ALPS 2.x application fulldiag was not found (see ALPS_BIN)",
)


def alps_spectrum(job):
    """Run ``fulldiag`` on the job and return the sorted energies.

    ``fulldiag`` can fail without an exit code (a missing library, say), so
    the output file is checked, and the output of the application is shown if
    it is not there.
    """
    result = subprocess.run(
        [FULLDIAG, "--write-xml", os.path.basename(job.job_file)],
        cwd=job.directory,
        check=False,
        capture_output=True,
        text=True,
        timeout=50,
    )
    path = os.path.join(job.directory, f"{job.name}.task1.out.h5")
    if not os.path.exists(path):
        pytest.fail(
            f"fulldiag did not write {path}.\n"
            f"directory: {job.directory}\n"
            f"exit code: {result.returncode}\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
    with h5py.File(path, "r") as store:
        sectors = store["spectrum/sectors"]
        energies = [sectors[key]["energies"][()] for key in sectors]
    return np.sort(np.concatenate(energies))


def qalma_spectrum(system):
    matrix = system.global_operator("Hamiltonian").to_qutip().full()
    return np.sort(np.linalg.eigvalsh(matrix))


CASES = [
    # A graph that ALPS has, referred to by name.
    ("chain lattice", "spin", {"L": 6, "J": 1}, "library"),
    ("square lattice", "spin", {"L": 3, "W": 3, "J": 1, "h": 0.3}, "library"),
    # The same graph, written out.
    ("chain lattice", "spin", {"L": 6, "J": 1}, "explicit"),
    # A graph that is not the one of ALPS (QALMA's ladder has more edges).
    ("ladder", "spin", {"L": 3, "J": 1, "J1": 0.5}, "auto"),
    ("open chain lattice", "hardcore boson", {"L": 5, "t": 1, "V": 0.5}, "auto"),
]


@pytest.mark.parametrize("graph,model,parms,mode", CASES)
def test_spectrum_of_exported_job(tmp_path, graph, model, parms, mode):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        system = build_system(graph, model, **parms)
    job = export_alps_job(system, tmp_path, "job", graph=mode)
    assert np.allclose(alps_spectrum(job), qalma_spectrum(system), atol=1e-8)


# Lattices and models that are read from the libraries that QALMA exports.
LIBRARY_CASES = [
    ("honeycomb lattice", "spin", {"L": 2, "W": 2, "J": 1}),
    ("five-open", "spin", {"L": 2, "J": 1, "h": 0.2}),
    ("open chain lattice", "hardcore boson", {"L": 5, "t": 1, "V": 0.5}),
]


@pytest.mark.parametrize("graph,model,parms", LIBRARY_CASES)
def test_spectrum_with_exported_libraries(tmp_path, graph, model, parms):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        system = build_system(graph, model, **parms)
    export_alps_lattice_library(tmp_path / "qalma.lattices.xml")
    export_alps_model_library(tmp_path / "qalma.models.xml")
    params = alps_parameters(system)
    params["LATTICE_LIBRARY"] = "qalma.lattices.xml"
    params["MODEL_LIBRARY"] = "qalma.models.xml"
    job = write_alps_job(tmp_path, "job", [params])
    assert np.allclose(alps_spectrum(job), qalma_spectrum(system), atol=1e-8)


def test_run_fulldiag_and_read_the_results(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        system = build_system("open chain lattice", "spin", L=6, J=1, h=0.3)
    job = export_alps_job(system, tmp_path, "job")
    run = run_alps_job(job, "fulldiag", bin_dir=os.path.dirname(FULLDIAG), timeout=50)
    (results,) = run.results()
    exact = qalma_spectrum(system)
    assert np.allclose(results.energies, exact, atol=1e-8)
    for temperature in (0.3, 1.0, 5.0):
        reference = spectrum_thermodynamics(exact, temperature)
        values = results.thermodynamics(temperature)
        assert values["energy"] == pytest.approx(reference["energy"], abs=1e-8)


DIRLOOP_SSE = find_alps("dirloop_sse")


@pytest.mark.skipif(DIRLOOP_SSE is None, reason="dirloop_sse was not found")
def test_run_dirloop_sse_and_compare_with_exact_diagonalization(tmp_path):
    """The Monte Carlo energy is compatible with the exact one (high T)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        system = build_system("chain lattice", "spin", L=6, J=1)
    temperature = 10.0
    job = export_alps_job(
        system,
        tmp_path,
        "job",
        parameters={"temperature": temperature, "Steps": 100},
        seed=12345,
    )
    run = run_alps_job(
        job, "dirloop_sse", bin_dir=os.path.dirname(DIRLOOP_SSE), timeout=50
    )
    (results,) = run.results()
    energy = results["Energy"]
    exact = spectrum_thermodynamics(qalma_spectrum(system), temperature)["energy"]
    assert energy.count > 1000
    assert abs(energy.mean - exact) < 5 * energy.error


CHECKSIGN = find_alps("checksign")

SIGN_CASES = [
    ("chain lattice", "spin", {"L": 6, "J": 1}),
    ("chain lattice", "spin", {"L": 5, "J": 1}),
    ("chain lattice", "spin", {"L": 6, "J": 1, "Gamma": 1}),
    ("chain lattice", "spin", {"L": 6, "J": -1, "Gamma": 1}),
    ("nnn chain lattice", "spin", {"L": 6, "J": 1, "J_prima": 0.5}),
    ("square lattice", "spin", {"L": 4, "W": 4, "J": 1}),
    ("triangular lattice", "spin", {"L": 4, "W": 4, "J": 1}),
    ("chain lattice", "hardcore boson", {"L": 6, "t": 1, "V": 0.5}),
]


@pytest.mark.skipif(CHECKSIGN is None, reason="checksign was not found")
@pytest.mark.parametrize("graph,model,parms", SIGN_CASES)
def test_native_sign_check_agrees_with_checksign(tmp_path, graph, model, parms):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        system = build_system(graph, model, **parms)
    job = export_alps_job(system, tmp_path, "job")
    (verdict,) = run_alps_checksign(job, bin_dir=os.path.dirname(CHECKSIGN), timeout=50)
    assert check_sign_problem(system).has_sign_problem == verdict.sign_problem
