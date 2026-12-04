window.BENCHMARK_DATA = {
  "lastUpdate": 1796392200594,
  "repoUrl": "https://github.com/QILPCM-IFLP-CONICET/QALMA",
  "entries": {
    "QALMA benchmarks (normalized)": [
      {
        "commit": {
          "author": {
            "email": "matera@fisica.unlp.edu.ar",
            "name": "Juan Mauricio Matera",
            "username": "mmatera"
          },
          "committer": {
            "email": "matera@fisica.unlp.edu.ar",
            "name": "Juan Mauricio Matera",
            "username": "mmatera"
          },
          "distinct": true,
          "id": "7ed5b083cb556720d887ce2f977f3fe7a84d7463",
          "message": "update TODO",
          "timestamp": "2026-12-04T10:49:19-03:00",
          "tree_id": "5f55541e6fb296c092af515f38c6032f90ad729c",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/7ed5b083cb556720d887ce2f977f3fe7a84d7463"
        },
        "date": 1796392200221,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.3142704205545024,
            "unit": "x reference (median)",
            "extra": "median: 0.0019495 s; reference: 0.00148333 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.37294702339657904,
            "unit": "x reference (median)",
            "extra": "median: 0.000553205 s; reference: 0.00148333 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 3.8093875013919316,
            "unit": "x reference (median)",
            "extra": "median: 0.00565059 s; reference: 0.00148333 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 7.042876385226989,
            "unit": "x reference (median)",
            "extra": "median: 0.0104469 s; reference: 0.00148333 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 42.61733837425287,
            "unit": "x reference (median)",
            "extra": "median: 0.0632157 s; reference: 0.00148333 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 536.3989499332241,
            "unit": "x reference (median)",
            "extra": "median: 0.795659 s; reference: 0.00148333 s"
          }
        ]
      }
    ]
  }
}