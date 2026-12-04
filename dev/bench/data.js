window.BENCHMARK_DATA = {
  "lastUpdate": 1796397839774,
  "repoUrl": "https://github.com/QILPCM-IFLP-CONICET/QALMA",
  "entries": {
    "QALMA benchmarks": [
      {
        "commit": {
          "author": {
            "email": "matera@fisica.unlp.edu.ar",
            "name": "Juan Mauricio Matera",
            "username": "mmatera"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "ef3b2a443291356c5c210bdaff7911a5e9663b73",
          "message": "Merge pull request #162 from QILPCM-IFLP-CONICET/warn_full_steps_on_algebraic_mf\n\nwarning when it uses the operator algebra",
          "timestamp": "2026-12-04T12:23:21-03:00",
          "tree_id": "f455dc3dbf5dea7ff87e8312fc243eeb22d392bd",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/ef3b2a443291356c5c210bdaff7911a5e9663b73"
        },
        "date": 1796397839075,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 894.1082287614089,
            "unit": "iter/sec",
            "range": "stddev: 0.00015598557759821438",
            "extra": "mean: 1.1184328337804037 msec\nrounds: 373"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 634.9409530317864,
            "unit": "iter/sec",
            "range": "stddev: 0.00013212490444403422",
            "extra": "mean: 1.5749495999983765 msec\nrounds: 10"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1832.4898993245179,
            "unit": "iter/sec",
            "range": "stddev: 0.00025189864767426857",
            "extra": "mean: 545.7055999973667 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 226.57961251386453,
            "unit": "iter/sec",
            "range": "stddev: 0.0002476904707806204",
            "extra": "mean: 4.413459749997628 msec\nrounds: 4"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 105.14453272611561,
            "unit": "iter/sec",
            "range": "stddev: 0.0006081075501306252",
            "extra": "mean: 9.510718000001361 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 19.520150710142463,
            "unit": "iter/sec",
            "range": "stddev: 0.0019412307624767898",
            "extra": "mean: 51.22911266665634 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.4571888792477699,
            "unit": "iter/sec",
            "range": "stddev: 0.06603418193879325",
            "extra": "mean: 686.252835333344 msec\nrounds: 3"
          }
        ]
      }
    ]
  }
}