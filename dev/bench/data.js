window.BENCHMARK_DATA = {
  "lastUpdate": 1796215777121,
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
          "id": "70b165d90d4609b9c02d09136056180ce4333735",
          "message": "Merge pull request #152 from QILPCM-IFLP-CONICET/improve_benchmarks_machinary\n\nImprove benchmarks machinary",
          "timestamp": "2026-12-02T09:48:30-03:00",
          "tree_id": "5d67ede2fda70456c469025b11eb016febed01d0",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/70b165d90d4609b9c02d09136056180ce4333735"
        },
        "date": 1796215776612,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 528.9140906021303,
            "unit": "iter/sec",
            "range": "stddev: 0.00003704492272090344",
            "extra": "mean: 1.8906662117123267 msec\nrounds: 222"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_operator_to_n_body-gibbs_sz_as_product-1]",
            "value": 18.883240736739207,
            "unit": "iter/sec",
            "range": "stddev: 0.00034155017522763474",
            "extra": "mean: 52.95701166666807 msec\nrounds: 3"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 600.2226826154558,
            "unit": "iter/sec",
            "range": "stddev: 0.000050821209503150403",
            "extra": "mean: 1.666048333332763 msec\nrounds: 12"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_operator_to_n_body-gibbs_sz_as_product-2]",
            "value": 548.7678460676126,
            "unit": "iter/sec",
            "range": "stddev: 0.00005940857697617259",
            "extra": "mean: 1.822264199999779 msec\nrounds: 10"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 3.1872080393931546,
            "unit": "iter/sec",
            "range": "stddev: 0.0011936268333200095",
            "extra": "mean: 313.75422866666725 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 2.5473717854603684,
            "unit": "iter/sec",
            "range": "stddev: 0.004178446111409915",
            "extra": "mean: 392.5614650000047 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 13.293997046003874,
            "unit": "iter/sec",
            "range": "stddev: 0.0024783162428364705",
            "extra": "mean: 75.22192133332813 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 0.896616739033778,
            "unit": "iter/sec",
            "range": "stddev: 0.06389505011353147",
            "extra": "mean: 1.1153037373333348 sec\nrounds: 3"
          }
        ]
      }
    ]
  }
}