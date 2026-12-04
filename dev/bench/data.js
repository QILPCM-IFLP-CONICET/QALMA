window.BENCHMARK_DATA = {
  "lastUpdate": 1796392198716,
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
        "date": 1796392198206,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 672.3560617850289,
            "unit": "iter/sec",
            "range": "stddev: 0.000049382453761119414",
            "extra": "mean: 1.4873071826631765 msec\nrounds: 323"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 509.66526374784735,
            "unit": "iter/sec",
            "range": "stddev: 0.0000641864881009388",
            "extra": "mean: 1.9620721111076969 msec\nrounds: 9"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1778.8202982282621,
            "unit": "iter/sec",
            "range": "stddev: 0.000038868538596701114",
            "extra": "mean: 562.1703333360983 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 176.1920105295806,
            "unit": "iter/sec",
            "range": "stddev: 0.00016897981490709307",
            "extra": "mean: 5.675626249988852 msec\nrounds: 4"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 94.46580578715268,
            "unit": "iter/sec",
            "range": "stddev: 0.0003443924291589617",
            "extra": "mean: 10.585841000003407 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 15.828139329409467,
            "unit": "iter/sec",
            "range": "stddev: 0.00016859093126689838",
            "extra": "mean: 63.17862000001166 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.2590479994607804,
            "unit": "iter/sec",
            "range": "stddev: 0.005508221947595626",
            "extra": "mean: 794.2508946666654 msec\nrounds: 3"
          }
        ]
      }
    ]
  }
}