"""The benchmarks that the dashboard tracks.

The dashboard (``.github/workflows/benchmark.yml``) shows how the time of a few
representative benchmarks evolves along the history of ``master``. The full
sets (``make benchmark``) take too long for a runner of GitHub and their
results are too noisy to follow there, so only the cases listed here are run
(``make benchmark-dashboard``).

Each entry is ``(module, test function, case identifier)``; the identifier is
``None`` for a test without parameters. The names are those of the dashboard
and of its history: renaming a case starts a new series. ``conftest.py`` marks
these tests with ``dashboard``, warns if an entry matches no test of a module
that was collected, and ``test/test_dashboard_benchmarks.py`` checks that
every entry exists.
"""

#: ``(module, test function, case identifier)`` of each benchmark.
DASHBOARD = (
    # A calibration of the speed of the machine: the dashboard runs on shared
    # runners, whose speed changes from one run to another.
    ("test/states/test_projections_benchmarks.py", "test_reference_benchmark", None),
    # Mean field of a generator with three-body terms (chiral spin on a
    # triangular strip), without fields and with two variational fields.
    (
        "test/meanfield/test_meanfield_benchmarks.py",
        "test_chiral_variational_quadratic_mfa_benchmark",
        "0",
    ),
    (
        "test/meanfield/test_meanfield_benchmarks.py",
        "test_chiral_variational_quadratic_mfa_benchmark",
        "2",
    ),
    # MaxEnt evolution: a local perturbation with adaptive bases and memory, and
    # a polarized generator with a single basis and first-order evolution.
    (
        "test/evolution/test_evolution_benchmarks.py",
        "test_adaptive_maxent_evolution_benchmark",
        "local-adaptive-memory-2",
    ),
    (
        "test/evolution/test_evolution_benchmarks.py",
        "test_adaptive_maxent_evolution_benchmark",
        "polarized-single-basis-first-order-2",
    ),
    # Projections of operators with a reference state: the one-body projection
    # of the Hamiltonian (the step of the mean field) and the two-body projection
    # of a three-body operator.
    (
        "test/states/test_projections_benchmarks.py",
        "test_nbody_projection_benchmark",
        "Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1",
    ),
    (
        "test/states/test_projections_benchmarks.py",
        "test_nbody_projection_benchmark",
        "sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2",
    ),
    # Matrix product states: DMRG with two chain lengths and correlations.
    ("test/mps/test_mps_benchmarks.py", "test_dmrg_benchmark", "8"),
    ("test/mps/test_mps_benchmarks.py", "test_dmrg_benchmark", "12"),
    ("test/mps/test_mps_benchmarks.py", "test_mps_expect_benchmark", None),
    # RPA: free energy and reduced generator of two sites.
    ("test/meanfield/test_rpa_benchmarks.py", "test_rpa_free_energy_benchmark", None),
    (
        "test/meanfield/test_rpa_benchmarks.py",
        "test_rpa_reduced_generator_benchmark",
        "static",
    ),
    (
        "test/meanfield/test_rpa_benchmarks.py",
        "test_rpa_reduced_generator_benchmark",
        "dynamic",
    ),
)

#: The modules with benchmarks of the dashboard, without repetitions.
FILES = tuple(dict.fromkeys(module for module, _, _ in DASHBOARD))


def node_id(module: str, function: str, case_id) -> str:
    """The identifier of the test in ``pytest``."""
    suffix = "" if case_id is None else f"[{case_id}]"
    return f"{module}::{function}{suffix}"


#: The identifiers of the tests of the dashboard.
NODE_IDS = tuple(node_id(*entry) for entry in DASHBOARD)
