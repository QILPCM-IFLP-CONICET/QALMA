window.BENCHMARK_DATA = {
  "lastUpdate": 1796219085185,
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
      },
      {
        "commit": {
          "author": {
            "email": "mmatera@fisica.unlp.edu.ar",
            "name": "mmatera"
          },
          "committer": {
            "email": "mmatera@fisica.unlp.edu.ar",
            "name": "mmatera"
          },
          "distinct": true,
          "id": "8b17093c6263a72c5990e34dd50bffb444e243a3",
          "message": "fix pytest windows workflow",
          "timestamp": "2026-12-02T10:44:05-03:00",
          "tree_id": "85fad106f8f3f298d03b8f406da17e7c9e6bfb1a",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/8b17093c6263a72c5990e34dd50bffb444e243a3"
        },
        "date": 1796219084651,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 958.9045161551966,
            "unit": "iter/sec",
            "range": "stddev: 0.000019237584570743502",
            "extra": "mean: 1.0428567006958933 msec\nrounds: 431"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_operator_to_n_body-gibbs_sz_as_product-1]",
            "value": 34.41960576540572,
            "unit": "iter/sec",
            "range": "stddev: 0.0003294920077049622",
            "extra": "mean: 29.053209000001818 msec\nrounds: 3"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1050.3948557834547,
            "unit": "iter/sec",
            "range": "stddev: 0.00005426630137345021",
            "extra": "mean: 952.0229411768522 usec\nrounds: 17"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_operator_to_n_body-gibbs_sz_as_product-2]",
            "value": 879.8615650943372,
            "unit": "iter/sec",
            "range": "stddev: 0.0004517197310894681",
            "extra": "mean: 1.1365424285725925 msec\nrounds: 14"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 5.5013183634390534,
            "unit": "iter/sec",
            "range": "stddev: 0.000439210102976257",
            "extra": "mean: 181.77461000000505 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 4.4428470270233165,
            "unit": "iter/sec",
            "range": "stddev: 0.0008902662147145008",
            "extra": "mean: 225.0808983333362 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 23.854473589258617,
            "unit": "iter/sec",
            "range": "stddev: 0.0003526356715280418",
            "extra": "mean: 41.92085799999745 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.346015609660459,
            "unit": "iter/sec",
            "range": "stddev: 0.12460183927795905",
            "extra": "mean: 742.9334346666726 msec\nrounds: 3"
          }
        ]
      }
    ]
  }
}