#!/usr/bin/env python
"""Write the reference file ``simulation_format1_v0_9_0.h5``.

The file covers the types of the format 1 that ``simulation_format1.h5``
(written before 0.9.0) does not have: ``pauli_string``, ``pauli_sum``,
``tensor_product`` and ``mps_gs``. ``test/io/test_reference_file.py`` checks
that every later version of QALMA reads it.

The file must be written by QALMA 0.9.0, not by the code being tested, so that
it freezes what the released version writes::

    git worktree add /tmp/qalma-0.9.0 v0.9.0
    PYTHONPATH=/tmp/qalma-0.9.0 python test/data/make_reference_file_v0_9_0.py

Never replace the file once it is in the repository.
"""

import sys
from pathlib import Path

import numpy as np

import qalma
from qalma import build_system
from qalma.evolution import Simulation
from qalma.mps import MPSGSOperator
from qalma.operators import PauliStringOperator, TensorProductOperator, to_pauli_sum
from qalma.operators.states import GibbsDensityOperator

FILENAME = Path(__file__).parent / "simulation_format1_v0_9_0.h5"


def build_simulation() -> Simulation:
    """Build a simulation with the types added in 0.9.0."""
    system = build_system("open chain lattice", "spin", L=6, h=0.3, J=1)
    sites = tuple(system.sites)
    ham = system.global_operator("Hamiltonian")
    sz_total = system.global_operator("Sz")
    sx_0 = system.site_operator("Sx", sites[0])

    pauli_string = PauliStringOperator({sites[0]: "X", sites[2]: "Y"}, 0.5j, system)
    pauli_sum = to_pauli_sum(ham)
    tensor_product = TensorProductOperator(
        0b11, {sites[1]: np.array([[0.5, 1.0], [1.0, -0.5]])}, 0.25, system
    )
    unsolved = MPSGSOperator(ham, system, chi_max=8, dmrg_options={"seed": 3})
    ground_state = MPSGSOperator(
        ham,
        system,
        permutation=[3, 1, 0, 2, 5, 4],
        chi_max=16,
        prefactor=1.0,
        dmrg_options={"max_sweeps": 12, "tol": 1e-10, "seed": 4},
    ).solve()
    gibbs_pauli = GibbsDensityOperator(pauli_sum * 0.7, system)
    gibbs_pauli.normalize()

    states = [ground_state, gibbs_pauli, pauli_sum + sz_total * 0.1]
    observables = {"energy": ham, "sz": sz_total, "sx_0": sx_0}

    def expect(state, operator):
        if not hasattr(state, "expect"):
            state = GibbsDensityOperator(state)
        return float(np.real(state.expect(operator)))

    return Simulation(
        parameters={
            "system": system,
            "qalma": qalma.__version__,
            "operators": {
                "pauli_string": pauli_string,
                "pauli_sum": pauli_sum,
                "tensor_product": tensor_product,
                "mps_unsolved": unsolved,
            },
            "observables": observables,
        },
        stats={"dmrg_energy": float(ground_state.dmrg_info["energies"][-1])},
        time_span=[0.0, 0.5, 1.0],
        expect_ops={
            name: [expect(state, operator) for state in states]
            for name, operator in observables.items()
        },
        states=states,
    )


if __name__ == "__main__":
    if not qalma.__version__.startswith("0.9.0"):
        sys.exit(f"This file must be written by QALMA 0.9.0, not {qalma.__version__}.")
    if FILENAME.exists() and "--force" not in sys.argv:
        sys.exit(f"{FILENAME} exists: reference files must not be replaced.")
    build_simulation().save_hdf5(FILENAME, mode="w")
    print("written", FILENAME)
