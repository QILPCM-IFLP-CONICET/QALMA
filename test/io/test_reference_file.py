"""Compatibility with the files written by earlier versions of the format.

* ``test/data/simulation_format1.h5`` was written with
  ``test/data/make_reference_file.py`` by the development version that
  introduced the format 1 (``1.0.0.dev0``: the version numbers were moved
  back to 0.9.x before the first release). It has the 13 types of the
  first implementation.
* ``test/data/simulation_format1_v0_9_0.h5`` was written by QALMA 0.9.0 with
  ``test/data/make_reference_file_v0_9_0.py``. It has the types added before
  that release: ``pauli_string``, ``pauli_sum``, ``tensor_product`` and
  ``mps_gs``.

These tests must keep passing, without replacing the files, in every later
version: a simulation stored today has to be readable in the future.
"""

import datetime
import math
from pathlib import Path

import h5py
import numpy as np
import pytest

from qalma.evolution import Simulation
from qalma.io import FORMAT_VERSION
from qalma.operators.states import GibbsDensityOperator

DATA = Path(__file__).parents[1] / "data"
REFERENCE_FILE = DATA / "simulation_format1.h5"
REFERENCE_FILE_V0_9_0 = DATA / "simulation_format1_v0_9_0.h5"

STATE_CLASSES = [
    "GibbsDensityOperator",
    "GibbsProductDensityOperator",
    "ProductDensityOperator",
    "MixtureDensityOperator",
    "BlockDensityOperator",
    "RPAGibbsDensityOperator",
    "BlockDensityOperator",
    "SumOperator",
]
OPERATOR_CLASSES = {
    "scalar": "ScalarOperator",
    "local": "LocalOperator",
    "product": "ProductOperator",
    "sum": "SumOperator",
    "one_body": "OneBodyOperator",
    "qutip": "BlockOperator",
    "quadratic": "QuadraticFormOperator",
}
# Some of the values stored in the file, to detect errors that affect in
# the same way the states and the observables.
ENERGY = [-0.43249454706689594, 0.5052727510921726, 0.0, -0.10812363676672399]
SX_0 = [0.0, -0.06885630425691658, 0.2, 0.15]


@pytest.mark.parametrize(
    ["filename", "written_by"],
    [(REFERENCE_FILE, "1.0.0.dev0"), (REFERENCE_FILE_V0_9_0, "0.9.0")],
    ids=["format1", "v0.9.0"],
)
def test_the_files_are_the_original_ones(filename, written_by):
    with h5py.File(filename, "r") as h5file:
        assert h5file.attrs["format"] == "qalma-simulation"
        assert h5file.attrs["format_version"] == 1
        assert h5file.attrs["qalma_version"] == written_by
    assert FORMAT_VERSION >= 1


def test_load_reference_file():
    simulation = Simulation.load_hdf5(REFERENCE_FILE)
    system = simulation.system
    sites = list(system.sites)
    assert sites == ["1[0]", "1[1]", "1[2]"]
    assert system.dimensions == {site: 2 for site in sites}
    assert system.name == "spin on chain lattice"

    parameters = simulation.parameters
    assert parameters["system"] is system
    assert parameters["order"] == 3
    assert parameters["tol"] == 1.0e-3
    assert parameters["method"] == "reference file"
    assert parameters["update_condition"] is None
    assert parameters["nested"] == {
        "list": [1, 2, 3],
        "tuple": (1.5, "a", None),
        7: 1 + 2j,
    }
    stats = simulation.stats
    assert stats["run time"] == datetime.timedelta(seconds=12.5)
    assert stats["names"] == ["a", "b"]
    assert np.array_equal(stats["matrix"], np.arange(6.0).reshape(2, 3))
    assert np.allclose(stats["errors"], [0.01 * step for step in range(8)])
    assert simulation.time_span == [0.25 * step for step in range(8)]

    operators = parameters["operators"]
    assert {
        name: type(operator).__name__ for name, operator in operators.items()
    } == OPERATOR_CLASSES
    assert operators["scalar"].prefactor == 1.5 - 2j
    assert operators["product"].prefactor == 2 - 1j
    assert operators["qutip"].site_names == {"1[2]": 0, "1[0]": 1}
    assert [type(term).__name__ for term in operators["sum"].terms].count(
        "BlockOperator"
    ) >= 1

    # The operators stored in the file agree with the ones that the system
    # of the file builds from the description of the model.
    observables = parameters["observables"]
    for name, rebuilt in (
        ("energy", system.global_operator("Hamiltonian")),
        ("sz", system.global_operator("Sz")),
        ("sx_0", system.site_operator("Sx", "1[0]")),
        ("energy", operators["quadratic"].as_sum_of_products()),
    ):
        difference = (observables[name] - rebuilt).to_qutip()
        assert abs(difference.full()).max() < 1e-12, name

    states = list(simulation.states)
    assert [type(state).__name__ for state in states] == STATE_CLASSES
    assert states[0].normalized and states[0].free_energy != 0
    assert states[5].n_tau == 8
    assert sorted(states[6].system.sites) == sites[:2]

    # The expectation values of the stored states are the stored ones.
    for name, operator in observables.items():
        expected = simulation.expect_ops[name]
        assert len(expected) == len(states)
        for state, value in zip(states, expected):
            if math.isnan(value):
                continue
            if not hasattr(state, "expect"):
                state = GibbsDensityOperator(state)
            assert abs(state.expect(operator) - value) < 1e-10, name
    assert np.allclose(simulation.expect_ops["energy"][:4], ENERGY)
    assert np.allclose(simulation.expect_ops["sx_0"][:4], SX_0)


def test_load_reference_file_v0_9_0():
    simulation = Simulation.load_hdf5(REFERENCE_FILE_V0_9_0)
    system = simulation.system
    sites = list(system.sites)
    assert len(sites) == 6
    assert simulation.parameters["qalma"] == "0.9.0"
    assert simulation.time_span == [0.0, 0.5, 1.0]

    operators = simulation.parameters["operators"]
    assert {name: type(op).__name__ for name, op in operators.items()} == {
        "pauli_string": "PauliStringOperator",
        "pauli_sum": "PauliSumOperator",
        "tensor_product": "TensorProductOperator",
        "mps_unsolved": "MPSGSOperator",
    }
    assert operators["pauli_string"].prefactor == 0.5j
    assert not operators["mps_unsolved"].solved
    assert operators["mps_unsolved"].chi_max == 8

    observables = simulation.parameters["observables"]
    ham = system.global_operator("Hamiltonian")
    for operator in (observables["energy"], operators["pauli_sum"]):
        difference = (operator - ham).to_qutip()
        assert abs(difference.full()).max() < 1e-12

    states = list(simulation.states)
    assert [type(state).__name__ for state in states] == [
        "MPSGSOperator",
        "GibbsDensityOperator",
        "SumOperator",
    ]
    ground_state = states[0]
    assert ground_state.solved
    assert ground_state.order == tuple(f"1[{i}]" for i in (3, 1, 0, 2, 5, 4))
    assert ground_state.dmrg_info["energies"][-1] == simulation.stats["dmrg_energy"]
    assert type(states[1].k).__name__ == "PauliSumOperator"

    # The expectation values of the stored states are the stored ones.
    for name, operator in observables.items():
        for state, value in zip(states, simulation.expect_ops[name]):
            if not hasattr(state, "expect"):
                state = GibbsDensityOperator(state)
            assert abs(state.expect(operator) - value) < 1e-9, name
    assert np.isclose(simulation.expect_ops["energy"][0], -2.4935771338879262)
