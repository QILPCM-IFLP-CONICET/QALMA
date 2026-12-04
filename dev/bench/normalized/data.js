window.BENCHMARK_DATA = {
  "lastUpdate": 1796397841602,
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
        "date": 1796397841164,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.4437701306241415,
            "unit": "x reference (median)",
            "extra": "median: 0.00155229 s; reference: 0.00107517 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.4468301203568513,
            "unit": "x reference (median)",
            "extra": "median: 0.000480417 s; reference: 0.00107517 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.143954846146659,
            "unit": "x reference (median)",
            "extra": "median: 0.00445544 s; reference: 0.00107517 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 8.797299396433035,
            "unit": "x reference (median)",
            "extra": "median: 0.00945857 s; reference: 0.00107517 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 47.76606703966823,
            "unit": "x reference (median)",
            "extra": "median: 0.0513565 s; reference: 0.00107517 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 672.5889847922438,
            "unit": "x reference (median)",
            "extra": "median: 0.723145 s; reference: 0.00107517 s"
          }
        ]
      }
    ]
  }
}