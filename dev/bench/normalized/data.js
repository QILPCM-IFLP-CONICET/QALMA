window.BENCHMARK_DATA = {
  "lastUpdate": 1796221225727,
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
          "id": "22c221544bb2bf8f2ad954b3233e731e3878e776",
          "message": "normalize benchmarks",
          "timestamp": "2026-12-02T11:16:21-03:00",
          "tree_id": "2d1934865cba3d011cd2e02c969e02d25f8c01cd",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/22c221544bb2bf8f2ad954b3233e731e3878e776"
        },
        "date": 1796221045913,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_operator_to_n_body-gibbs_sz_as_product-1]",
            "value": 31.2510888656782,
            "unit": "x reference (median)",
            "extra": "median: 0.034473 s; reference: 0.0011031 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1.0063906408923537,
            "unit": "x reference (median)",
            "extra": "median: 0.00111015 s; reference: 0.0011031 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_operator_to_n_body-gibbs_sz_as_product-2]",
            "value": 1.1087501331472969,
            "unit": "x reference (median)",
            "extra": "median: 0.00122306 s; reference: 0.0011031 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 189.66187032429525,
            "unit": "x reference (median)",
            "extra": "median: 0.209216 s; reference: 0.0011031 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 234.5832177119982,
            "unit": "x reference (median)",
            "extra": "median: 0.258768 s; reference: 0.0011031 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 43.1534710213747,
            "unit": "x reference (median)",
            "extra": "median: 0.0476025 s; reference: 0.0011031 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 730.8670113024579,
            "unit": "x reference (median)",
            "extra": "median: 0.806218 s; reference: 0.0011031 s"
          }
        ]
      },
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
          "id": "26b99e466af15c2120e23423c536c4a6f14181e9",
          "message": "remove duplicated entry in CHANGES.rst",
          "timestamp": "2026-12-02T11:19:32-03:00",
          "tree_id": "6142330097ba7b29fb1575dc2918b4161b040005",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/26b99e466af15c2120e23423c536c4a6f14181e9"
        },
        "date": 1796221225520,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_operator_to_n_body-gibbs_sz_as_product-1]",
            "value": 31.803836694023737,
            "unit": "x reference (median)",
            "extra": "median: 0.0349 s; reference: 0.00109735 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1.030747682382404,
            "unit": "x reference (median)",
            "extra": "median: 0.00113109 s; reference: 0.00109735 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_operator_to_n_body-gibbs_sz_as_product-2]",
            "value": 1.1292640185306075,
            "unit": "x reference (median)",
            "extra": "median: 0.0012392 s; reference: 0.00109735 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 191.3980267027432,
            "unit": "x reference (median)",
            "extra": "median: 0.210031 s; reference: 0.00109735 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 236.66975197578174,
            "unit": "x reference (median)",
            "extra": "median: 0.25971 s; reference: 0.00109735 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 44.53109169267963,
            "unit": "x reference (median)",
            "extra": "median: 0.0488662 s; reference: 0.00109735 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 670.0550398195393,
            "unit": "x reference (median)",
            "extra": "median: 0.735286 s; reference: 0.00109735 s"
          }
        ]
      }
    ]
  }
}