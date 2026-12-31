window.BENCHMARK_DATA = {
  "lastUpdate": 1798742155325,
  "repoUrl": "https://github.com/QILPCM-IFLP-CONICET/QALMA",
  "entries": {
    "QALMA benchmarks": [
      {
        "commit": {
          "author": {
            "name": "Juan Mauricio Matera",
            "username": "mmatera",
            "email": "matera@fisica.unlp.edu.ar"
          },
          "committer": {
            "name": "Juan Mauricio Matera",
            "username": "mmatera",
            "email": "matera@fisica.unlp.edu.ar"
          },
          "id": "e7d948ab3affe5721f8c85e44a67bb3711bd0dc2",
          "message": "tag v0.9.0",
          "timestamp": "2026-12-04T13:09:23Z",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/e7d948ab3affe5721f8c85e44a67bb3711bd0dc2"
        },
        "date": 1795521190000,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 610.466789832398,
            "unit": "iter/sec",
            "range": "stddev: 0.00004033890498173798",
            "extra": "mean: 1.6380907473681692 msec\nrounds: 285"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 23.402728299426727,
            "unit": "iter/sec",
            "range": "stddev: 0.00036262622393599774",
            "extra": "mean: 42.73006066666577 msec\nrounds: 3"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 561.8459028306639,
            "unit": "iter/sec",
            "range": "stddev: 0.00007050107930551975",
            "extra": "mean: 1.7798474545455438 msec\nrounds: 11"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 3.0588031443480665,
            "unit": "iter/sec",
            "range": "stddev: 0.0008979280495459009",
            "extra": "mean: 326.92525566666814 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 1.4877718351685338,
            "unit": "iter/sec",
            "range": "stddev: 0.03786298821633313",
            "extra": "mean: 672.1460753333328 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 12.985031954562707,
            "unit": "iter/sec",
            "range": "stddev: 0.0006065408428643917",
            "extra": "mean: 77.01174733333005 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 0.4802672479759524,
            "unit": "iter/sec",
            "range": "stddev: 0.19618166229921075",
            "extra": "mean: 2.082174048333338 sec\nrounds: 3"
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
          "id": "3e0bfb1663ca3b8db4eb82cb81515ae53e8b606a",
          "message": "fix test",
          "timestamp": "2026-12-02T11:04:52-03:00",
          "tree_id": "fd37ad09260641eac1f590bec2ce281ec892437d",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/3e0bfb1663ca3b8db4eb82cb81515ae53e8b606a"
        },
        "date": 1796220346308,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 673.9067097642096,
            "unit": "iter/sec",
            "range": "stddev: 0.00003448005543112377",
            "extra": "mean: 1.4838849139072763 msec\nrounds: 302"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_operator_to_n_body-gibbs_sz_as_product-1]",
            "value": 24.12623502398279,
            "unit": "iter/sec",
            "range": "stddev: 0.0003177484104914738",
            "extra": "mean: 41.44865533333094 msec\nrounds: 3"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 771.0362225656927,
            "unit": "iter/sec",
            "range": "stddev: 0.000030602177496072144",
            "extra": "mean: 1.2969559285715653 msec\nrounds: 14"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_operator_to_n_body-gibbs_sz_as_product-2]",
            "value": 693.8797435856529,
            "unit": "iter/sec",
            "range": "stddev: 0.00005291294811027186",
            "extra": "mean: 1.441171916667372 msec\nrounds: 12"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 3.9495623041735315,
            "unit": "iter/sec",
            "range": "stddev: 0.0048483354296403325",
            "extra": "mean: 253.19261300000068 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 3.182115141624595,
            "unit": "iter/sec",
            "range": "stddev: 0.0023297526160131676",
            "extra": "mean: 314.25638466666567 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 17.111521253995313,
            "unit": "iter/sec",
            "range": "stddev: 0.0004004955574053737",
            "extra": "mean: 58.44015766666644 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.0726694001458081,
            "unit": "iter/sec",
            "range": "stddev: 0.028281290342998932",
            "extra": "mean: 932.2536840000002 msec\nrounds: 3"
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
          "id": "0b630f095350219bf39d396df938e43a04345cc2",
          "message": "dashboard\n\nfix pytest windows workflow\n\nfix test",
          "timestamp": "2026-12-02T11:05:44-03:00",
          "tree_id": "724937de9b68bb5154210525a8c434ac787bf11a",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/0b630f095350219bf39d396df938e43a04345cc2"
        },
        "date": 1796220398789,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 662.9772679952458,
            "unit": "iter/sec",
            "range": "stddev: 0.00005440388594238658",
            "extra": "mean: 1.5083473420195321 msec\nrounds: 307"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_operator_to_n_body-gibbs_sz_as_product-1]",
            "value": 24.118264197914982,
            "unit": "iter/sec",
            "range": "stddev: 0.0003851316591678202",
            "extra": "mean: 41.46235366666436 msec\nrounds: 3"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 770.6849925281701,
            "unit": "iter/sec",
            "range": "stddev: 0.00004927684183276016",
            "extra": "mean: 1.2975470000000655 msec\nrounds: 13"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_operator_to_n_body-gibbs_sz_as_product-2]",
            "value": 692.828326147462,
            "unit": "iter/sec",
            "range": "stddev: 0.00006514611550995126",
            "extra": "mean: 1.443359000000181 msec\nrounds: 12"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 3.9207455015276835,
            "unit": "iter/sec",
            "range": "stddev: 0.0011848135619041036",
            "extra": "mean: 255.05353500000422 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 3.22078535114677,
            "unit": "iter/sec",
            "range": "stddev: 0.0006976464953645355",
            "extra": "mean: 310.4832799999997 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 16.803533312556382,
            "unit": "iter/sec",
            "range": "stddev: 0.00047413394457559966",
            "extra": "mean: 59.51129333333446 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.0884705570722562,
            "unit": "iter/sec",
            "range": "stddev: 0.11232853859510454",
            "extra": "mean: 918.7203029999982 msec\nrounds: 3"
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
          "id": "22c221544bb2bf8f2ad954b3233e731e3878e776",
          "message": "normalize benchmarks",
          "timestamp": "2026-12-02T11:16:21-03:00",
          "tree_id": "2d1934865cba3d011cd2e02c969e02d25f8c01cd",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/22c221544bb2bf8f2ad954b3233e731e3878e776"
        },
        "date": 1796221044279,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 903.3295347060523,
            "unit": "iter/sec",
            "range": "stddev: 0.00002318660066283131",
            "extra": "mean: 1.1070157252473813 msec\nrounds: 404"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_operator_to_n_body-gibbs_sz_as_product-1]",
            "value": 29.003403327020226,
            "unit": "iter/sec",
            "range": "stddev: 0.00020441341238909485",
            "extra": "mean: 34.47871233333425 msec\nrounds: 3"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 898.5595508991662,
            "unit": "iter/sec",
            "range": "stddev: 0.00002677404891171311",
            "extra": "mean: 1.1128922941159825 msec\nrounds: 17"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_operator_to_n_body-gibbs_sz_as_product-2]",
            "value": 764.2871750098241,
            "unit": "iter/sec",
            "range": "stddev: 0.00028268268457629103",
            "extra": "mean: 1.3084087142861531 msec\nrounds: 14"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.771568376973249,
            "unit": "iter/sec",
            "range": "stddev: 0.0006646229679735904",
            "extra": "mean: 209.57469766666748 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 3.8723982908071126,
            "unit": "iter/sec",
            "range": "stddev: 0.0009992867152249538",
            "extra": "mean: 258.23789933332836 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 20.951678013606347,
            "unit": "iter/sec",
            "range": "stddev: 0.0002730869491063848",
            "extra": "mean: 47.72887400000059 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.2704352882772898,
            "unit": "iter/sec",
            "range": "stddev: 0.08166573986902882",
            "extra": "mean: 787.1317880000012 msec\nrounds: 3"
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
        "date": 1796221223795,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 907.5720164754875,
            "unit": "iter/sec",
            "range": "stddev: 0.000027875000740030965",
            "extra": "mean: 1.1018409358669432 msec\nrounds: 421"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_operator_to_n_body-gibbs_sz_as_product-1]",
            "value": 28.663163524894138,
            "unit": "iter/sec",
            "range": "stddev: 0.00017241633573458496",
            "extra": "mean: 34.88798433332363 msec\nrounds: 3"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 883.7869830325676,
            "unit": "iter/sec",
            "range": "stddev: 0.00002925129221052273",
            "extra": "mean: 1.1314943750004858 msec\nrounds: 16"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_operator_to_n_body-gibbs_sz_as_product-2]",
            "value": 746.2313023160157,
            "unit": "iter/sec",
            "range": "stddev: 0.00035546963108487736",
            "extra": "mean: 1.3400670769188905 msec\nrounds: 13"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.761783563175414,
            "unit": "iter/sec",
            "range": "stddev: 0.00015781867921650105",
            "extra": "mean: 210.00534500000376 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 3.849392167054725,
            "unit": "iter/sec",
            "range": "stddev: 0.0008324880519693515",
            "extra": "mean: 259.78127366667536 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 20.395079752276594,
            "unit": "iter/sec",
            "range": "stddev: 0.0005137162174448766",
            "extra": "mean: 49.03143366666048 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.3095998996165263,
            "unit": "iter/sec",
            "range": "stddev: 0.05622218761671527",
            "extra": "mean: 763.591995000013 msec\nrounds: 3"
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
          "id": "1f5f2799c67714074e78300862b89e21541cf1fc",
          "message": "improve TODOs",
          "timestamp": "2026-12-02T14:12:21-03:00",
          "tree_id": "e372905071c011a0b740ba17c1630ef027a08f69",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/1f5f2799c67714074e78300862b89e21541cf1fc"
        },
        "date": 1796231586942,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 665.8682992235499,
            "unit": "iter/sec",
            "range": "stddev: 0.00003400157935829387",
            "extra": "mean: 1.5017984805194533 msec\nrounds: 308"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_operator_to_n_body-gibbs_sz_as_product-1]",
            "value": 24.116444419027054,
            "unit": "iter/sec",
            "range": "stddev: 0.00008674636660995108",
            "extra": "mean: 41.4654823333341 msec\nrounds: 3"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 763.3899968644853,
            "unit": "iter/sec",
            "range": "stddev: 0.00003801661952220859",
            "extra": "mean: 1.3099464285717082 msec\nrounds: 14"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_operator_to_n_body-gibbs_sz_as_product-2]",
            "value": 699.9162792442396,
            "unit": "iter/sec",
            "range": "stddev: 0.00004742546434566863",
            "extra": "mean: 1.4287423076939814 msec\nrounds: 13"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.017150624697687,
            "unit": "iter/sec",
            "range": "stddev: 0.0016588806167521272",
            "extra": "mean: 248.93266233333122 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 3.2072732438652904,
            "unit": "iter/sec",
            "range": "stddev: 0.0005508580201427421",
            "extra": "mean: 311.79133300000217 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 17.272515302324795,
            "unit": "iter/sec",
            "range": "stddev: 0.0003633245330850096",
            "extra": "mean: 57.89544733333685 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.117751122000906,
            "unit": "iter/sec",
            "range": "stddev: 0.04224708330042621",
            "extra": "mean: 894.6535416666658 msec\nrounds: 3"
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
          "id": "fbd2cacee85addc15c08b3ad84e278f3c9d99a06",
          "message": "update TODO",
          "timestamp": "2026-12-02T15:18:43-03:00",
          "tree_id": "4b4c7bb6237d75aa9553864552d632908b5fdbf9",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/fbd2cacee85addc15c08b3ad84e278f3c9d99a06"
        },
        "date": 1796235632393,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 572.6993172851494,
            "unit": "iter/sec",
            "range": "stddev: 0.000023718771629373745",
            "extra": "mean: 1.7461169759035975 msec\nrounds: 249"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_operator_to_n_body-gibbs_sz_as_product-1]",
            "value": 14.920313069746483,
            "unit": "iter/sec",
            "range": "stddev: 0.0004007085951453144",
            "extra": "mean: 67.0227223333318 msec\nrounds: 3"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 478.5785833211443,
            "unit": "iter/sec",
            "range": "stddev: 0.000033424787435331137",
            "extra": "mean: 2.089521000000458 msec\nrounds: 9"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_operator_to_n_body-gibbs_sz_as_product-2]",
            "value": 463.6112794566574,
            "unit": "iter/sec",
            "range": "stddev: 0.00007895387877055464",
            "extra": "mean: 2.1569794444431523 msec\nrounds: 9"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 2.4187252796299092,
            "unit": "iter/sec",
            "range": "stddev: 0.0026880149096006447",
            "extra": "mean: 413.44091800000155 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 1.953938954232868,
            "unit": "iter/sec",
            "range": "stddev: 0.014701423068588912",
            "extra": "mean: 511.7867156666662 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 10.997188063000849,
            "unit": "iter/sec",
            "range": "stddev: 0.00044474797584471347",
            "extra": "mean: 90.93233600000161 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 0.7819604481287916,
            "unit": "iter/sec",
            "range": "stddev: 0.04048592387699526",
            "extra": "mean: 1.278837059333334 sec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "b9581c45db1f2020b03225aedc450022d18644ca",
          "message": "Merge pull request #153 from QILPCM-IFLP-CONICET/more_on_vmf\n\nmore on improving vmf",
          "timestamp": "2026-12-02T21:41:30-03:00",
          "tree_id": "66536fd17710258513fafb15c2af03f690483665",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/b9581c45db1f2020b03225aedc450022d18644ca"
        },
        "date": 1796258540620,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 681.6810893946538,
            "unit": "iter/sec",
            "range": "stddev: 0.000026525874721882547",
            "extra": "mean: 1.466961627009515 msec\nrounds: 311"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_operator_to_n_body-gibbs_sz_as_product-1]",
            "value": 24.597124920778896,
            "unit": "iter/sec",
            "range": "stddev: 0.0002695281755172018",
            "extra": "mean: 40.65515799999986 msec\nrounds: 3"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 782.0087929075157,
            "unit": "iter/sec",
            "range": "stddev: 0.000040146489851478836",
            "extra": "mean: 1.27875799999894 msec\nrounds: 15"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_operator_to_n_body-gibbs_sz_as_product-2]",
            "value": 709.7917574718633,
            "unit": "iter/sec",
            "range": "stddev: 0.00005451180381779185",
            "extra": "mean: 1.4088639230776652 msec\nrounds: 13"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 211.27261963891308,
            "unit": "iter/sec",
            "range": "stddev: 0.00006843142877776236",
            "extra": "mean: 4.733221000000398 msec\nrounds: 4"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 104.67873833509431,
            "unit": "iter/sec",
            "range": "stddev: 0.00020236719838230877",
            "extra": "mean: 9.553038333332134 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 17.67846826208232,
            "unit": "iter/sec",
            "range": "stddev: 0.0003304529596416588",
            "extra": "mean: 56.56598666666449 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.227436711143559,
            "unit": "iter/sec",
            "range": "stddev: 0.040286922302602834",
            "extra": "mean: 814.7059566666665 msec\nrounds: 3"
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
          "id": "e0ea2b494fea23817fc2c46ec14b4d9929250d65",
          "message": "QALMA_ALLTESTS False for 0, False or strings",
          "timestamp": "2026-12-02T21:48:13-03:00",
          "tree_id": "e322a50fe87e5996f8377ba68d7a4fe835f3c11f",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/e0ea2b494fea23817fc2c46ec14b4d9929250d65"
        },
        "date": 1796258969995,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 575.4028436406473,
            "unit": "iter/sec",
            "range": "stddev: 0.00005212174661733152",
            "extra": "mean: 1.7379128571434792 msec\nrounds: 231"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_operator_to_n_body-gibbs_sz_as_product-1]",
            "value": 14.496731190073,
            "unit": "iter/sec",
            "range": "stddev: 0.00021487493583761326",
            "extra": "mean: 68.98106799998989 msec\nrounds: 3"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 442.1876496984677,
            "unit": "iter/sec",
            "range": "stddev: 0.00005872609468384581",
            "extra": "mean: 2.2614833333357685 msec\nrounds: 9"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_operator_to_n_body-gibbs_sz_as_product-2]",
            "value": 459.00307859020296,
            "unit": "iter/sec",
            "range": "stddev: 0.00007120962416310158",
            "extra": "mean: 2.1786346250038946 msec\nrounds: 8"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 129.33671390760765,
            "unit": "iter/sec",
            "range": "stddev: 0.00017589354051986844",
            "extra": "mean: 7.731756666667404 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 71.36568466686555,
            "unit": "iter/sec",
            "range": "stddev: 0.0015312810246260872",
            "extra": "mean: 14.012336666676598 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 10.611671269991538,
            "unit": "iter/sec",
            "range": "stddev: 0.0005051869825452986",
            "extra": "mean: 94.2358630000039 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 0.7142529469114126,
            "unit": "iter/sec",
            "range": "stddev: 0.18856753429914663",
            "extra": "mean: 1.4000642270000014 sec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "cf23dd21f31f2e094ffe1bc334ed10b697879fb4",
          "message": "Merge pull request #155 from QILPCM-IFLP-CONICET/allow_specify_reference\n\nAllow specify reference",
          "timestamp": "2026-12-03T07:44:27-03:00",
          "tree_id": "4ae0b0190158ce8ff4b73acce2b91a632c8da076",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/cf23dd21f31f2e094ffe1bc334ed10b697879fb4"
        },
        "date": 1796294703883,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 861.7021566529702,
            "unit": "iter/sec",
            "range": "stddev: 0.00007173220413472556",
            "extra": "mean: 1.1604937881137578 msec\nrounds: 387"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_operator_to_n_body-gibbs_sz_as_product-1]",
            "value": 25.231180693101553,
            "unit": "iter/sec",
            "range": "stddev: 0.0021755182393956886",
            "extra": "mean: 39.6334999999984 msec\nrounds: 3"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 778.7459853395122,
            "unit": "iter/sec",
            "range": "stddev: 0.000084925403756169",
            "extra": "mean: 1.284115769231256 msec\nrounds: 13"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_operator_to_n_body-gibbs_sz_as_product-2]",
            "value": 684.4882694409952,
            "unit": "iter/sec",
            "range": "stddev: 0.0003169572840122583",
            "extra": "mean: 1.4609454166638614 msec\nrounds: 12"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 201.50119735396015,
            "unit": "iter/sec",
            "range": "stddev: 0.0013918067222264416",
            "extra": "mean: 4.9627496666602156 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 112.04764684254303,
            "unit": "iter/sec",
            "range": "stddev: 0.00023437943661258002",
            "extra": "mean: 8.92477466666719 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 20.992209077477323,
            "unit": "iter/sec",
            "range": "stddev: 0.000450484331585712",
            "extra": "mean: 47.63672066666421 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.343785631231896,
            "unit": "iter/sec",
            "range": "stddev: 0.09915532529306789",
            "extra": "mean: 744.1663139999974 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "f42ee215b6257c0f29be5830e2070f0f8d0aef86",
          "message": "Merge pull request #154 from QILPCM-IFLP-CONICET/trivial_quiral_MF_case\n\nensure that the variational mean field not be worst than the fully mi…",
          "timestamp": "2026-12-03T10:01:12-03:00",
          "tree_id": "9db5e1e0a4b8f63670dd0fceb8030cd44e0c3854",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/f42ee215b6257c0f29be5830e2070f0f8d0aef86"
        },
        "date": 1796302910131,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 658.2810570070571,
            "unit": "iter/sec",
            "range": "stddev: 0.00002237638097705371",
            "extra": "mean: 1.5191079696970218 msec\nrounds: 297"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_operator_to_n_body-gibbs_sz_as_product-1]",
            "value": 24.0494017037957,
            "unit": "iter/sec",
            "range": "stddev: 0.00031445223829446094",
            "extra": "mean: 41.58107599999757 msec\nrounds: 3"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 768.5827948130765,
            "unit": "iter/sec",
            "range": "stddev: 0.000038239756379861967",
            "extra": "mean: 1.3010959999998508 msec\nrounds: 14"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_operator_to_n_body-gibbs_sz_as_product-2]",
            "value": 710.9914798054328,
            "unit": "iter/sec",
            "range": "stddev: 0.000034341170796397176",
            "extra": "mean: 1.4064866153862436 msec\nrounds: 13"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 226.61582978653811,
            "unit": "iter/sec",
            "range": "stddev: 0.000045642066428984466",
            "extra": "mean: 4.41275439999913 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 106.91587474078187,
            "unit": "iter/sec",
            "range": "stddev: 0.00045000070334078924",
            "extra": "mean: 9.353148000000052 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 17.521219978717642,
            "unit": "iter/sec",
            "range": "stddev: 0.000366914512394126",
            "extra": "mean: 57.07365133333534 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.146473070880017,
            "unit": "iter/sec",
            "range": "stddev: 0.12031221163727063",
            "extra": "mean: 872.240286666667 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "a0c59a0d838d2f565c6e9d273a12234462098174",
          "message": "Merge pull request #157 from QILPCM-IFLP-CONICET/meanfield_8\n\nflat pauli strings in meanfield. Use quad-opt for search step",
          "timestamp": "2026-12-03T22:22:57-03:00",
          "tree_id": "f5c7a28faee45dba70062e669f15247a8a34d3c2",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/a0c59a0d838d2f565c6e9d273a12234462098174"
        },
        "date": 1796347484916,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 515.2802606805487,
            "unit": "iter/sec",
            "range": "stddev: 0.00005062115348299979",
            "extra": "mean: 1.940691457264955 msec\nrounds: 234"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_operator_to_n_body-gibbs_sz_as_product-1]",
            "value": 18.594304311706612,
            "unit": "iter/sec",
            "range": "stddev: 0.0006598870457706901",
            "extra": "mean: 53.77990933333384 msec\nrounds: 3"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 599.2049095584382,
            "unit": "iter/sec",
            "range": "stddev: 0.00004907225088910076",
            "extra": "mean: 1.6688781818174903 msec\nrounds: 11"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_operator_to_n_body-gibbs_sz_as_product-2]",
            "value": 525.4540755172835,
            "unit": "iter/sec",
            "range": "stddev: 0.0000682067930042673",
            "extra": "mean: 1.9031158888920017 msec\nrounds: 9"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 143.09045525130279,
            "unit": "iter/sec",
            "range": "stddev: 0.00009499680500595364",
            "extra": "mean: 6.988586333335434 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 75.8288567978217,
            "unit": "iter/sec",
            "range": "stddev: 0.00041555060487390513",
            "extra": "mean: 13.187591666669126 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 13.487537549024657,
            "unit": "iter/sec",
            "range": "stddev: 0.0009297192152526656",
            "extra": "mean: 74.14251833332723 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 0.9346242237664594,
            "unit": "iter/sec",
            "range": "stddev: 0.13184497883043406",
            "extra": "mean: 1.0699487286666738 sec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "44a3e59837ce2401d943d8294d9b08caf1c6a5f0",
          "message": "Merge pull request #156 from QILPCM-IFLP-CONICET/cleanup_projections\n\ncleanup n-body projections dead code",
          "timestamp": "2026-12-03T22:53:57-03:00",
          "tree_id": "806df749d71228ba6f89e7819182b290bd4373a4",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/44a3e59837ce2401d943d8294d9b08caf1c6a5f0"
        },
        "date": 1796349278232,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 654.3634177647338,
            "unit": "iter/sec",
            "range": "stddev: 0.00004177860540396745",
            "extra": "mean: 1.5282027889271992 msec\nrounds: 289"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 67.89157706091746,
            "unit": "iter/sec",
            "range": "stddev: 0.0004029380847005638",
            "extra": "mean: 14.729367666665402 msec\nrounds: 3"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1437.0929621300381,
            "unit": "iter/sec",
            "range": "stddev: 0.00008413105792186895",
            "extra": "mean: 695.8492083336173 usec\nrounds: 24"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 188.1699880629878,
            "unit": "iter/sec",
            "range": "stddev: 0.00009302905104733355",
            "extra": "mean: 5.314343749999395 msec\nrounds: 4"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 95.02615674153279,
            "unit": "iter/sec",
            "range": "stddev: 0.0004722186610651248",
            "extra": "mean: 10.523418333332776 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 17.36796582910677,
            "unit": "iter/sec",
            "range": "stddev: 0.0009508417047043487",
            "extra": "mean: 57.57726666666466 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.1797843466136588,
            "unit": "iter/sec",
            "range": "stddev: 0.17035108186490122",
            "extra": "mean: 847.6125343333341 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "cb82d09da1d95b915f1078fed829498faf1a85ab",
          "message": "Merge pull request #159 from QILPCM-IFLP-CONICET/cleanup_projections_3\n\nnbody projections round3",
          "timestamp": "2026-12-04T07:50:58-03:00",
          "tree_id": "b8ad827e0c9108a502ca4f620514efc6da10f0c7",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/cb82d09da1d95b915f1078fed829498faf1a85ab"
        },
        "date": 1796381499001,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 684.4249639187407,
            "unit": "iter/sec",
            "range": "stddev: 0.000029517175460290444",
            "extra": "mean: 1.4610805460315244 msec\nrounds: 315"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 578.4360765952221,
            "unit": "iter/sec",
            "range": "stddev: 0.00003670779492565306",
            "extra": "mean: 1.7287995000003775 msec\nrounds: 10"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1917.9749866560414,
            "unit": "iter/sec",
            "range": "stddev: 0.00013079895304796873",
            "extra": "mean: 521.3832333358444 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 193.26980426024468,
            "unit": "iter/sec",
            "range": "stddev: 0.00004985285361405087",
            "extra": "mean: 5.174113999999008 msec\nrounds: 4"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 96.47314753541157,
            "unit": "iter/sec",
            "range": "stddev: 0.0001901622846183778",
            "extra": "mean: 10.36557866667446 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 17.74439969444687,
            "unit": "iter/sec",
            "range": "stddev: 0.00019356559448983546",
            "extra": "mean: 56.35580900000529 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.2889822974067158,
            "unit": "iter/sec",
            "range": "stddev: 0.13180177015125866",
            "extra": "mean: 775.8058446666686 msec\nrounds: 3"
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
      },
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
          "id": "0384757444f0f1a54f0d8e9184e18adb896148a8",
          "message": "Merge pull request #161 from QILPCM-IFLP-CONICET/blas_bm\n\nadd blas benchmarks",
          "timestamp": "2026-12-04T15:01:18-03:00",
          "tree_id": "f16794f64bb2d670aa2d783d0f8fd51f82aea21e",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/0384757444f0f1a54f0d8e9184e18adb896148a8"
        },
        "date": 1796407317940,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 772.9363020416735,
            "unit": "iter/sec",
            "range": "stddev: 0.0000637385473491811",
            "extra": "mean: 1.2937676718748348 msec\nrounds: 384"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 594.3058840087706,
            "unit": "iter/sec",
            "range": "stddev: 0.00013171971498662584",
            "extra": "mean: 1.6826351999995381 msec\nrounds: 10"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 2060.052451682876,
            "unit": "iter/sec",
            "range": "stddev: 0.00004164976574403498",
            "extra": "mean: 485.4245333331638 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 195.01218314240066,
            "unit": "iter/sec",
            "range": "stddev: 0.00035454939375284794",
            "extra": "mean: 5.127884749999367 msec\nrounds: 4"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 102.08496286452082,
            "unit": "iter/sec",
            "range": "stddev: 0.0003288765950773739",
            "extra": "mean: 9.795762000003094 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 17.81833346623842,
            "unit": "iter/sec",
            "range": "stddev: 0.0024012756762315473",
            "extra": "mean: 56.121971333332965 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.3943213838312907,
            "unit": "iter/sec",
            "range": "stddev: 0.02196640539211854",
            "extra": "mean: 717.194767 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "98bd0e288e19b50c65f1d329e8f60387890ee246",
          "message": "Merge pull request #163 from QILPCM-IFLP-CONICET/cache_gibbs_reduced_states\n\ncache of the reduced states of a Gibbs state.",
          "timestamp": "2026-12-04T15:16:38-03:00",
          "tree_id": "9c26679473ab0636130aec52b05aeb79e610efe3",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/98bd0e288e19b50c65f1d329e8f60387890ee246"
        },
        "date": 1796408236736,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 680.6327698929606,
            "unit": "iter/sec",
            "range": "stddev: 0.000053255865475784204",
            "extra": "mean: 1.4692210605100082 msec\nrounds: 314"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 572.4192164808215,
            "unit": "iter/sec",
            "range": "stddev: 0.00007265576012910968",
            "extra": "mean: 1.7469713999958003 msec\nrounds: 10"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 2033.5387478477091,
            "unit": "iter/sec",
            "range": "stddev: 0.00003229291881896702",
            "extra": "mean: 491.7536000031456 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 191.16820115763304,
            "unit": "iter/sec",
            "range": "stddev: 0.00002395077602548077",
            "extra": "mean: 5.230995500006941 msec\nrounds: 4"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 99.25893937585171,
            "unit": "iter/sec",
            "range": "stddev: 0.00013049178781605607",
            "extra": "mean: 10.074659333336436 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 17.76540000509324,
            "unit": "iter/sec",
            "range": "stddev: 0.0009241852676748357",
            "extra": "mean: 56.28919133333928 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.3663600160064528,
            "unit": "iter/sec",
            "range": "stddev: 0.01233583488807496",
            "extra": "mean: 731.871533333333 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "5d7445883c2e488ff0d3fed11f28ed24ab7d960d",
          "message": "Merge pull request #164 from QILPCM-IFLP-CONICET/cov_sigma_direct\n\nCov sigma direct",
          "timestamp": "2026-12-04T18:19:39-03:00",
          "tree_id": "4cb83a76e8b2cb844ae9e4484cfae787193a013c",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/5d7445883c2e488ff0d3fed11f28ed24ab7d960d"
        },
        "date": 1796419228968,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 523.8598006091413,
            "unit": "iter/sec",
            "range": "stddev: 0.00004577611140455748",
            "extra": "mean: 1.908907686440543 msec\nrounds: 236"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 444.56376041843464,
            "unit": "iter/sec",
            "range": "stddev: 0.000050646022517594264",
            "extra": "mean: 2.249396124998526 msec\nrounds: 8"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1500.882027960784,
            "unit": "iter/sec",
            "range": "stddev: 0.00008247810250679391",
            "extra": "mean: 666.2748846148012 usec\nrounds: 26"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 147.3966074215262,
            "unit": "iter/sec",
            "range": "stddev: 0.00013728844889561738",
            "extra": "mean: 6.784416666661741 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 81.2972945317324,
            "unit": "iter/sec",
            "range": "stddev: 0.0010749166326558506",
            "extra": "mean: 12.300532333332134 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 13.770274612187404,
            "unit": "iter/sec",
            "range": "stddev: 0.0007292187069243185",
            "extra": "mean: 72.6201929999964 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.1076096906424382,
            "unit": "iter/sec",
            "range": "stddev: 0.01968956140958714",
            "extra": "mean: 902.8451163333339 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "6ca205ba4065c8c8d111fddb316998f690bf3d92",
          "message": "Merge pull request #165 from QILPCM-IFLP-CONICET/envvars_in_pytest\n\nimprove handling environment variables in pytest",
          "timestamp": "2026-12-04T18:28:56-03:00",
          "tree_id": "0adfebde8c5c4b408e18477cb90f59891d010da7",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/6ca205ba4065c8c8d111fddb316998f690bf3d92"
        },
        "date": 1796419786311,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 895.3274284619744,
            "unit": "iter/sec",
            "range": "stddev: 0.000045129878520851485",
            "extra": "mean: 1.11690982339035 msec\nrounds: 419"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 687.9956793941348,
            "unit": "iter/sec",
            "range": "stddev: 0.000029869728660511443",
            "extra": "mean: 1.4534974999852086 msec\nrounds: 12"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 2435.7335755643635,
            "unit": "iter/sec",
            "range": "stddev: 0.000030389934221450863",
            "extra": "mean: 410.5539333333278 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 236.8533595360682,
            "unit": "iter/sec",
            "range": "stddev: 0.00003120447921437462",
            "extra": "mean: 4.2220216000259825 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 123.30549478889884,
            "unit": "iter/sec",
            "range": "stddev: 0.0001309972573694167",
            "extra": "mean: 8.109938666658914 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 21.24457775526846,
            "unit": "iter/sec",
            "range": "stddev: 0.0005168704419980926",
            "extra": "mean: 47.07083433333992 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.3578172581742902,
            "unit": "iter/sec",
            "range": "stddev: 0.030138182465594007",
            "extra": "mean: 736.4761303333202 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "40191b2929cd62fc313291cf8337cca6b7c7bcdb",
          "message": "Merge pull request #166 from QILPCM-IFLP-CONICET/qutip_block_policy\n\nqutip block policy",
          "timestamp": "2026-12-04T22:27:28-03:00",
          "tree_id": "9bbf9d1ff3ff6538b068fd620d18b81bb52ad696",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/40191b2929cd62fc313291cf8337cca6b7c7bcdb"
        },
        "date": 1796434098009,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 566.0356864161163,
            "unit": "iter/sec",
            "range": "stddev: 0.000013189901464653925",
            "extra": "mean: 1.7666730631977479 msec\nrounds: 269"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 398.2631403079579,
            "unit": "iter/sec",
            "range": "stddev: 0.000054366521875366876",
            "extra": "mean: 2.5109027142877136 msec\nrounds: 7"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1321.9677823814263,
            "unit": "iter/sec",
            "range": "stddev: 0.0000481881352372957",
            "extra": "mean: 756.448086956079 usec\nrounds: 23"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 125.18266759167122,
            "unit": "iter/sec",
            "range": "stddev: 0.0001624897767596208",
            "extra": "mean: 7.988326333337644 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 69.63160840519585,
            "unit": "iter/sec",
            "range": "stddev: 0.00041435153615820847",
            "extra": "mean: 14.361294000001598 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 10.80470115140289,
            "unit": "iter/sec",
            "range": "stddev: 0.0007089853991006042",
            "extra": "mean: 92.55230533332792 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 0.868860695022885,
            "unit": "iter/sec",
            "range": "stddev: 0.044370179532786456",
            "extra": "mean: 1.1509324863333366 sec\nrounds: 3"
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
          "id": "1e984355018f57611c95009a735568ae9339b239",
          "message": "update normalized benchmark unit label",
          "timestamp": "2026-12-05T00:01:31-03:00",
          "tree_id": "287cac6d57709b1f635fe7b44abd1c382bbfc59e",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/1e984355018f57611c95009a735568ae9339b239"
        },
        "date": 1796439748789,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 565.4655908850162,
            "unit": "iter/sec",
            "range": "stddev: 0.000019936580660171953",
            "extra": "mean: 1.7684542014924187 msec\nrounds: 268"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 394.03363279672215,
            "unit": "iter/sec",
            "range": "stddev: 0.00004241699700331575",
            "extra": "mean: 2.5378544285733335 msec\nrounds: 7"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1280.0422096957495,
            "unit": "iter/sec",
            "range": "stddev: 0.0000634357079629104",
            "extra": "mean: 781.2242380957795 usec\nrounds: 21"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 130.42401412157358,
            "unit": "iter/sec",
            "range": "stddev: 0.00015692394744599547",
            "extra": "mean: 7.667299666669199 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 74.46320037323348,
            "unit": "iter/sec",
            "range": "stddev: 0.000999272223976031",
            "extra": "mean: 13.429452333336181 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 10.936730253557776,
            "unit": "iter/sec",
            "range": "stddev: 0.0009739534573902125",
            "extra": "mean: 91.43500633333208 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 0.8813857750493241,
            "unit": "iter/sec",
            "range": "stddev: 0.1155703467365024",
            "extra": "mean: 1.1345769676666702 sec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "88a82af4e8b993d704d395c9d7a1d0da2c05a663",
          "message": "Merge pull request #167 from QILPCM-IFLP-CONICET/improve_lowlevel_orthogonalize\n\nimprove svd and cholesky orthogonalization",
          "timestamp": "2026-12-05T00:07:41-03:00",
          "tree_id": "14728074df4100d46e52ebc4fb99ad73155c9cf0",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/88a82af4e8b993d704d395c9d7a1d0da2c05a663"
        },
        "date": 1796440108528,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 575.5673391243449,
            "unit": "iter/sec",
            "range": "stddev: 0.000021040594332908346",
            "extra": "mean: 1.7374161666667487 msec\nrounds: 258"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 397.1136644260009,
            "unit": "iter/sec",
            "range": "stddev: 0.000053358245767215965",
            "extra": "mean: 2.5181707142851093 msec\nrounds: 7"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1296.7135659167611,
            "unit": "iter/sec",
            "range": "stddev: 0.000052652336052768055",
            "extra": "mean: 771.1803333321433 usec\nrounds: 21"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 126.66811884627042,
            "unit": "iter/sec",
            "range": "stddev: 0.00008201419394782071",
            "extra": "mean: 7.89464633333381 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 68.21713450243003,
            "unit": "iter/sec",
            "range": "stddev: 0.00028240602979124333",
            "extra": "mean: 14.659073666666226 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 10.58398513923798,
            "unit": "iter/sec",
            "range": "stddev: 0.000676969772677582",
            "extra": "mean: 94.48237000000148 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 0.7852727087341035,
            "unit": "iter/sec",
            "range": "stddev: 0.15120567385980677",
            "extra": "mean: 1.273442956666668 sec\nrounds: 3"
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
          "id": "4eb0630f9c9e617dd4327af0446d786d7fc45680",
          "message": "optimize sum simplify",
          "timestamp": "2026-12-05T00:22:53-03:00",
          "tree_id": "468c4a74ed743ed5ccf96bef5de040b9594e01d3",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/4eb0630f9c9e617dd4327af0446d786d7fc45680"
        },
        "date": 1796441015070,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 649.7164415178158,
            "unit": "iter/sec",
            "range": "stddev: 0.000030062130424499283",
            "extra": "mean: 1.5391329757084178 msec\nrounds: 247"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 505.3934465518976,
            "unit": "iter/sec",
            "range": "stddev: 0.0000917983605552253",
            "extra": "mean: 1.97865644444464 msec\nrounds: 9"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1685.8662480922965,
            "unit": "iter/sec",
            "range": "stddev: 0.00005900242606637816",
            "extra": "mean: 593.1668666666685 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 176.94245994871432,
            "unit": "iter/sec",
            "range": "stddev: 0.0000727984661439411",
            "extra": "mean: 5.651554750000898 msec\nrounds: 4"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 89.26524969587737,
            "unit": "iter/sec",
            "range": "stddev: 0.0004196771137470611",
            "extra": "mean: 11.202567666667088 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 15.19257384964529,
            "unit": "iter/sec",
            "range": "stddev: 0.0004833904638565078",
            "extra": "mean: 65.8216316666677 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 0.9302056459201287,
            "unit": "iter/sec",
            "range": "stddev: 0.24970371720845613",
            "extra": "mean: 1.0750311013333327 sec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "8c7724545c169e9b60da8069ce8f11c7e6908b3b",
          "message": "Merge pull request #168 from QILPCM-IFLP-CONICET/limit_cache_DenseTermCache\n\nlimit cache size for DenseTermCache",
          "timestamp": "2026-12-05T00:23:43-03:00",
          "tree_id": "1e8e6c776b73cf6a9cc2c9dec12087943ce9d4c5",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/8c7724545c169e9b60da8069ce8f11c7e6908b3b"
        },
        "date": 1796441066433,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 568.5666209922588,
            "unit": "iter/sec",
            "range": "stddev: 0.00006603704815643808",
            "extra": "mean: 1.7588088415299625 msec\nrounds: 183"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 409.27860319529026,
            "unit": "iter/sec",
            "range": "stddev: 0.000022931926964082158",
            "extra": "mean: 2.4433234285713263 msec\nrounds: 7"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1334.9409582329893,
            "unit": "iter/sec",
            "range": "stddev: 0.000024856096260524542",
            "extra": "mean: 749.0967999990517 usec\nrounds: 25"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 132.6748943675285,
            "unit": "iter/sec",
            "range": "stddev: 0.000037372849090906445",
            "extra": "mean: 7.53722100000213 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 71.75539504298739,
            "unit": "iter/sec",
            "range": "stddev: 0.00007269073383261425",
            "extra": "mean: 13.93623433333365 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 11.14131753373708,
            "unit": "iter/sec",
            "range": "stddev: 0.0011182229228906433",
            "extra": "mean: 89.75599133333152 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 0.8904551620538669,
            "unit": "iter/sec",
            "range": "stddev: 0.046327372120200105",
            "extra": "mean: 1.1230211723333312 sec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "530404d1cdcd043ba5f6f94df31f01359651ed65",
          "message": "Merge pull request #169 from QILPCM-IFLP-CONICET/simplify_more\n\nfix simplify",
          "timestamp": "2026-12-05T00:56:14-03:00",
          "tree_id": "7b475a7b071dba5982e973717b62bbbca89438a9",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/530404d1cdcd043ba5f6f94df31f01359651ed65"
        },
        "date": 1796443013389,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 666.217031035024,
            "unit": "iter/sec",
            "range": "stddev: 0.000024069530625191084",
            "extra": "mean: 1.5010123629628864 msec\nrounds: 270"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 528.8051319015871,
            "unit": "iter/sec",
            "range": "stddev: 0.000041558063720419055",
            "extra": "mean: 1.8910557777758186 msec\nrounds: 9"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1767.1108162275996,
            "unit": "iter/sec",
            "range": "stddev: 0.00004018403317591235",
            "extra": "mean: 565.895466666196 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 179.12056103431402,
            "unit": "iter/sec",
            "range": "stddev: 0.0000934173620459991",
            "extra": "mean: 5.582831999998206 msec\nrounds: 4"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 91.78786514855999,
            "unit": "iter/sec",
            "range": "stddev: 0.00040839083181657884",
            "extra": "mean: 10.894686333334866 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 15.540354924300223,
            "unit": "iter/sec",
            "range": "stddev: 0.00042068899875119845",
            "extra": "mean: 64.34859466667102 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 0.9567072112432713,
            "unit": "iter/sec",
            "range": "stddev: 0.09416362081318227",
            "extra": "mean: 1.045251868333331 sec\nrounds: 3"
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
          "id": "e6b6572af494225166bb4969a3b130ec630e4cc7",
          "message": "Merge remote-tracking branch 'origin/master'",
          "timestamp": "2026-12-05T01:04:27-03:00",
          "tree_id": "7b475a7b071dba5982e973717b62bbbca89438a9",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/e6b6572af494225166bb4969a3b130ec630e4cc7"
        },
        "date": 1796443517647,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 574.1567371043805,
            "unit": "iter/sec",
            "range": "stddev: 0.00003081694586195839",
            "extra": "mean: 1.7416846923076372 msec\nrounds: 234"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 409.6213081724309,
            "unit": "iter/sec",
            "range": "stddev: 0.00007472900125468671",
            "extra": "mean: 2.4412792500019265 msec\nrounds: 8"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1296.3277142407755,
            "unit": "iter/sec",
            "range": "stddev: 0.0002002195560519379",
            "extra": "mean: 771.4098749988333 usec\nrounds: 24"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 134.65065359196996,
            "unit": "iter/sec",
            "range": "stddev: 0.00005904590108228366",
            "extra": "mean: 7.426625666669888 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 75.78320425936535,
            "unit": "iter/sec",
            "range": "stddev: 0.0009897214622046353",
            "extra": "mean: 13.195536000002525 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 11.237235806452663,
            "unit": "iter/sec",
            "range": "stddev: 0.0005010437072285738",
            "extra": "mean: 88.9898563333323 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 0.9109374267340634,
            "unit": "iter/sec",
            "range": "stddev: 0.057440587976251685",
            "extra": "mean: 1.097770242666665 sec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "14a13e910e2f9e67ad0f227202800946c0127025",
          "message": "Merge pull request #171 from QILPCM-IFLP-CONICET/bogoliubov_1.5\n\nimprove bogoliubov. Use solve instead of solve_triangular",
          "timestamp": "2026-12-05T08:16:31-03:00",
          "tree_id": "7b0cd1af4d3c1339319b13824423b0c9d79ad614",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/14a13e910e2f9e67ad0f227202800946c0127025"
        },
        "date": 1796469426831,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 667.478683139036,
            "unit": "iter/sec",
            "range": "stddev: 0.00003065686136443544",
            "extra": "mean: 1.4981751856061893 msec\nrounds: 264"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 577.9935209235497,
            "unit": "iter/sec",
            "range": "stddev: 0.00003428557622919693",
            "extra": "mean: 1.7301232000008326 msec\nrounds: 10"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 2038.1477394866467,
            "unit": "iter/sec",
            "range": "stddev: 0.000019003525115097998",
            "extra": "mean: 490.64156666673847 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 191.1302290184642,
            "unit": "iter/sec",
            "range": "stddev: 0.00009796657141347729",
            "extra": "mean: 5.23203474999967 msec\nrounds: 4"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 100.57915488969563,
            "unit": "iter/sec",
            "range": "stddev: 0.0004197213284975556",
            "extra": "mean: 9.942417999999028 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 17.655705653444464,
            "unit": "iter/sec",
            "range": "stddev: 0.0005586249648747026",
            "extra": "mean: 56.6389143333339 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.2199696405919038,
            "unit": "iter/sec",
            "range": "stddev: 0.08440529763018705",
            "extra": "mean: 819.6925290000011 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "7dadfe500127f973d530a69134f66b359a8f8bd1",
          "message": "Merge pull request #172 from QILPCM-IFLP-CONICET/dense_kron\n\nfaster kronecker product",
          "timestamp": "2026-12-05T09:14:10-03:00",
          "tree_id": "2fb44e3054a7cc40f1d3f991547f83f62dacf7a3",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/7dadfe500127f973d530a69134f66b359a8f8bd1"
        },
        "date": 1796472894523,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 554.1948781504752,
            "unit": "iter/sec",
            "range": "stddev: 0.00005986328252021884",
            "extra": "mean: 1.8044194189186997 msec\nrounds: 222"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 401.360988354532,
            "unit": "iter/sec",
            "range": "stddev: 0.000058247349719985894",
            "extra": "mean: 2.491522666664044 msec\nrounds: 6"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1316.4397859006654,
            "unit": "iter/sec",
            "range": "stddev: 0.00003501118994598642",
            "extra": "mean: 759.6245652176431 usec\nrounds: 23"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 129.8369118549493,
            "unit": "iter/sec",
            "range": "stddev: 0.00003316900651128199",
            "extra": "mean: 7.7019700000041285 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 70.22691862397512,
            "unit": "iter/sec",
            "range": "stddev: 0.0001619408892173231",
            "extra": "mean: 14.239554000004281 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 10.925236501690776,
            "unit": "iter/sec",
            "range": "stddev: 0.0003683778220929246",
            "extra": "mean: 91.53119933332714 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 0.763133510157747,
            "unit": "iter/sec",
            "range": "stddev: 0.1690207733885369",
            "extra": "mean: 1.3103866973333282 sec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "57f978e0508232ff88bf4516d36c0b5d27112caf",
          "message": "Merge pull request #173 from QILPCM-IFLP-CONICET/estadistico_final\n\nestadistico final",
          "timestamp": "2026-12-05T10:47:25-03:00",
          "tree_id": "f699592a640e0eabce0e250db0bda5de1dd0aab3",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/57f978e0508232ff88bf4516d36c0b5d27112caf"
        },
        "date": 1796478493789,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 905.2235024788502,
            "unit": "iter/sec",
            "range": "stddev: 0.00002418081090389481",
            "extra": "mean: 1.10469955459797 msec\nrounds: 348"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 683.8087906510139,
            "unit": "iter/sec",
            "range": "stddev: 0.000027938467747249247",
            "extra": "mean: 1.4623971111104892 msec\nrounds: 9"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 2348.4307159646,
            "unit": "iter/sec",
            "range": "stddev: 0.000023661166410980003",
            "extra": "mean: 425.8162666677852 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 228.7909214298245,
            "unit": "iter/sec",
            "range": "stddev: 0.00008047275775239513",
            "extra": "mean: 4.370802799999751 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 117.47550772725968,
            "unit": "iter/sec",
            "range": "stddev: 0.0003213628667030035",
            "extra": "mean: 8.512412666661362 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 20.109873646311843,
            "unit": "iter/sec",
            "range": "stddev: 0.0007742764138826295",
            "extra": "mean: 49.72681666666764 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.4755714752448006,
            "unit": "iter/sec",
            "range": "stddev: 0.029425481579379697",
            "extra": "mean: 677.7035316666703 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "a6ec5af86a0ffc166ae3fdebd109547d4c0eddd6",
          "message": "Merge pull request #174 from QILPCM-IFLP-CONICET/faster_hermitian_exp_by_eight\n\nfaster safe matrix exponentiation via eigh",
          "timestamp": "2026-12-05T11:34:17-03:00",
          "tree_id": "3cd91bf0e0eb2174ccc40e9bd111da0e545726d6",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/a6ec5af86a0ffc166ae3fdebd109547d4c0eddd6"
        },
        "date": 1796481287627,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 1021.2979574698293,
            "unit": "iter/sec",
            "range": "stddev: 0.000016161449296773438",
            "extra": "mean: 979.1461861702014 usec\nrounds: 376"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 899.806878947591,
            "unit": "iter/sec",
            "range": "stddev: 0.000013930161954477678",
            "extra": "mean: 1.1113495833345866 msec\nrounds: 12"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 2986.6047789093072,
            "unit": "iter/sec",
            "range": "stddev: 0.00009106104970029488",
            "extra": "mean: 334.8283666663102 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 300.8247561928774,
            "unit": "iter/sec",
            "range": "stddev: 0.00005428555634668827",
            "extra": "mean: 3.3241944999993223 msec\nrounds: 6"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 158.8556715208492,
            "unit": "iter/sec",
            "range": "stddev: 0.00024058263617001265",
            "extra": "mean: 6.295022333330754 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 26.535683936158396,
            "unit": "iter/sec",
            "range": "stddev: 0.00012369384052689892",
            "extra": "mean: 37.68510366666552 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 2.243445890052261,
            "unit": "iter/sec",
            "range": "stddev: 0.02637988206121866",
            "extra": "mean: 445.74286566666643 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "d83975e9cf7179923f831ac665d64d77fa6f49c9",
          "message": "Merge pull request #175 from QILPCM-IFLP-CONICET/faster_block_commutators\n\nfaster block commutators",
          "timestamp": "2026-12-05T12:02:43-03:00",
          "tree_id": "3643990857f154bea3e15a4822e62eb6a4adbb56",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/d83975e9cf7179923f831ac665d64d77fa6f49c9"
        },
        "date": 1796483005497,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 557.3911608737111,
            "unit": "iter/sec",
            "range": "stddev: 0.00003974446131558218",
            "extra": "mean: 1.7940722246698335 msec\nrounds: 227"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 402.65962048125465,
            "unit": "iter/sec",
            "range": "stddev: 0.00003635572966952054",
            "extra": "mean: 2.4834871666665017 msec\nrounds: 6"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1303.0590046638383,
            "unit": "iter/sec",
            "range": "stddev: 0.00003370880327233488",
            "extra": "mean: 767.4249565221944 usec\nrounds: 23"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 126.16305515109491,
            "unit": "iter/sec",
            "range": "stddev: 0.00021642899086119695",
            "extra": "mean: 7.926250666666116 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 68.98291838076814,
            "unit": "iter/sec",
            "range": "stddev: 0.00012722920673538334",
            "extra": "mean: 14.496342333333226 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 12.493964322010637,
            "unit": "iter/sec",
            "range": "stddev: 0.0008543644801877388",
            "extra": "mean: 80.0386469999997 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.161203746225984,
            "unit": "iter/sec",
            "range": "stddev: 0.04310300647478912",
            "extra": "mean: 861.1753133333314 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "a2ad08332ccb4dfe90ff5acd3a7bc04ff9416ece",
          "message": "Merge pull request #176 from QILPCM-IFLP-CONICET/improve_cov_kernel_dot_product\n\noptimize cov sp",
          "timestamp": "2026-12-05T13:09:18-03:00",
          "tree_id": "4f8cab7d3d766ef0d6ee9ec304d6d48510fb0705",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/a2ad08332ccb4dfe90ff5acd3a7bc04ff9416ece"
        },
        "date": 1796486993166,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 648.4182757068618,
            "unit": "iter/sec",
            "range": "stddev: 0.000035783530852606644",
            "extra": "mean: 1.5422143968873605 msec\nrounds: 257"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 569.399435198502,
            "unit": "iter/sec",
            "range": "stddev: 0.00003580214898150185",
            "extra": "mean: 1.7562363749998866 msec\nrounds: 8"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 2019.4751451431775,
            "unit": "iter/sec",
            "range": "stddev: 0.000025461638362132275",
            "extra": "mean: 495.1781666662214 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 190.1831182908756,
            "unit": "iter/sec",
            "range": "stddev: 0.00004398982803842399",
            "extra": "mean: 5.258090250000791 msec\nrounds: 4"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 98.63180264776622,
            "unit": "iter/sec",
            "range": "stddev: 0.00021851817843192463",
            "extra": "mean: 10.138717666665778 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 20.365960699872122,
            "unit": "iter/sec",
            "range": "stddev: 0.0006746616059007585",
            "extra": "mean: 49.10153833333671 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 2.1110973390939614,
            "unit": "iter/sec",
            "range": "stddev: 0.028635883597109536",
            "extra": "mean: 473.68730066666603 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "0b13aa738d69733a22ad227f2807bf7d4266e836",
          "message": "Merge pull request #177 from QILPCM-IFLP-CONICET/cov-reduce-once\n\nmore on reducing the impact of cov reduce",
          "timestamp": "2026-12-05T14:30:08-03:00",
          "tree_id": "1ba5293f191e9687199a96fe7179c283e962c4af",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/0b13aa738d69733a22ad227f2807bf7d4266e836"
        },
        "date": 1796491844090,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 667.0193854834672,
            "unit": "iter/sec",
            "range": "stddev: 0.0000464095677262858",
            "extra": "mean: 1.4992068023258165 msec\nrounds: 258"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 571.5651346702693,
            "unit": "iter/sec",
            "range": "stddev: 0.0000291798892324483",
            "extra": "mean: 1.749581874998185 msec\nrounds: 8"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1988.642333337068,
            "unit": "iter/sec",
            "range": "stddev: 0.00003724897627085986",
            "extra": "mean: 502.85563333147815 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 186.99881395999307,
            "unit": "iter/sec",
            "range": "stddev: 0.00016510682257071612",
            "extra": "mean: 5.34762750000084 msec\nrounds: 4"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 104.93036663474041,
            "unit": "iter/sec",
            "range": "stddev: 0.0007804839636480337",
            "extra": "mean: 9.530129666667145 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 20.37984553924728,
            "unit": "iter/sec",
            "range": "stddev: 0.0006710192420935847",
            "extra": "mean: 49.06808533333636 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 2.380112862254454,
            "unit": "iter/sec",
            "range": "stddev: 0.02332821163313365",
            "extra": "mean: 420.1481433333356 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "27618baf4d574300b992838216f8d9e64836f420",
          "message": "Merge pull request #178 from QILPCM-IFLP-CONICET/block_to_qutip_data_layer\n\nimprove the block to qutip  data layer",
          "timestamp": "2026-12-05T15:10:07-03:00",
          "tree_id": "4992cfd2d923aa5049cc74d497bc06555af0cc27",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/27618baf4d574300b992838216f8d9e64836f420"
        },
        "date": 1796494242218,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 661.223235917773,
            "unit": "iter/sec",
            "range": "stddev: 0.0000387139889086039",
            "extra": "mean: 1.5123485468746534 msec\nrounds: 256"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 577.1459107392909,
            "unit": "iter/sec",
            "range": "stddev: 0.000030137326174192073",
            "extra": "mean: 1.7326641000003917 msec\nrounds: 10"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 2045.797216485417,
            "unit": "iter/sec",
            "range": "stddev: 0.000023643279448403518",
            "extra": "mean: 488.8070000006906 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 192.07355648906673,
            "unit": "iter/sec",
            "range": "stddev: 0.00004165201990674616",
            "extra": "mean: 5.206338750003425 msec\nrounds: 4"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 100.14115897772513,
            "unit": "iter/sec",
            "range": "stddev: 0.00019278184745733388",
            "extra": "mean: 9.985903999996992 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 21.863397709743996,
            "unit": "iter/sec",
            "range": "stddev: 0.0011630948937487616",
            "extra": "mean: 45.738544999998965 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 2.721942824217293,
            "unit": "iter/sec",
            "range": "stddev: 0.023550158205396545",
            "extra": "mean: 367.38464566666806 msec\nrounds: 3"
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
          "id": "e30c426110b49a3dfe68adf519534be33ef42d9e",
          "message": "documentation on MAX_CACHE_ENTRIES",
          "timestamp": "2026-12-05T15:11:36-03:00",
          "tree_id": "1943da454ac769034dbb97f44a480ed2a8ad5b9a",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/e30c426110b49a3dfe68adf519534be33ef42d9e"
        },
        "date": 1796494338603,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 556.1554330089781,
            "unit": "iter/sec",
            "range": "stddev: 0.00009065571602633647",
            "extra": "mean: 1.7980584934497204 msec\nrounds: 229"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 400.58669928014365,
            "unit": "iter/sec",
            "range": "stddev: 0.00003957007060950523",
            "extra": "mean: 2.4963384999976412 msec\nrounds: 8"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1309.6258317137253,
            "unit": "iter/sec",
            "range": "stddev: 0.00004869900841729031",
            "extra": "mean: 763.5768750005785 usec\nrounds: 24"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 133.19938211470188,
            "unit": "iter/sec",
            "range": "stddev: 0.00008028997774744616",
            "extra": "mean: 7.507542333333579 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 76.80567845885919,
            "unit": "iter/sec",
            "range": "stddev: 0.0006430605646566368",
            "extra": "mean: 13.019870666667543 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 13.96179622529402,
            "unit": "iter/sec",
            "range": "stddev: 0.00042331828119800455",
            "extra": "mean: 71.62402200000173 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.8692871768262438,
            "unit": "iter/sec",
            "range": "stddev: 0.03408086699999154",
            "extra": "mean: 534.9632803333317 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "bfe0f57bae130b9c2ae375027da192b0adaac69a",
          "message": "Merge pull request #179 from QILPCM-IFLP-CONICET/api_fixes\n\napi fixes",
          "timestamp": "2026-12-05T20:40:12-03:00",
          "tree_id": "e8492582931ab0b6389cb247b7f1f063ff8cf44e",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/bfe0f57bae130b9c2ae375027da192b0adaac69a"
        },
        "date": 1796514051895,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 564.1423282153195,
            "unit": "iter/sec",
            "range": "stddev: 0.00006977249686703064",
            "extra": "mean: 1.7726023203462302 msec\nrounds: 231"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 402.78691720460455,
            "unit": "iter/sec",
            "range": "stddev: 0.00009713711804795928",
            "extra": "mean: 2.482702285715074 msec\nrounds: 7"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1344.5078367445515,
            "unit": "iter/sec",
            "range": "stddev: 0.000030462786834841183",
            "extra": "mean: 743.7665833330461 usec\nrounds: 24"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 131.88263605957263,
            "unit": "iter/sec",
            "range": "stddev: 0.000041808565419724296",
            "extra": "mean: 7.582499333333696 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 70.30466432546221,
            "unit": "iter/sec",
            "range": "stddev: 0.0005201582611442441",
            "extra": "mean: 14.223807333332653 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 14.156601830044103,
            "unit": "iter/sec",
            "range": "stddev: 0.000459865981436773",
            "extra": "mean: 70.63842099999817 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.8902838606193424,
            "unit": "iter/sec",
            "range": "stddev: 0.03106787056615545",
            "extra": "mean: 529.0210750000028 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "07158eeb8b54a33ccb01e7a734da8d5dbd1716d9",
          "message": "Merge pull request #180 from QILPCM-IFLP-CONICET/correct_doc_sphinx\n\nfix broken links in documentation",
          "timestamp": "2026-12-05T21:18:56-03:00",
          "tree_id": "ba56f5ab0a317e641d81009ec62c7a8612aad75b",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/07158eeb8b54a33ccb01e7a734da8d5dbd1716d9"
        },
        "date": 1796516375887,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 663.5124209172097,
            "unit": "iter/sec",
            "range": "stddev: 0.000047592955402262635",
            "extra": "mean: 1.5071307913386836 msec\nrounds: 254"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 571.3186497204887,
            "unit": "iter/sec",
            "range": "stddev: 0.000032293331958768224",
            "extra": "mean: 1.7503366999996217 msec\nrounds: 10"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 2047.039605438671,
            "unit": "iter/sec",
            "range": "stddev: 0.000023526321484067267",
            "extra": "mean: 488.510333333636 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 192.65958318379697,
            "unit": "iter/sec",
            "range": "stddev: 0.00003409050264984308",
            "extra": "mean: 5.190502250002282 msec\nrounds: 4"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 99.04151909614573,
            "unit": "iter/sec",
            "range": "stddev: 0.00019565458086084615",
            "extra": "mean: 10.096775666670036 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 21.83770631582458,
            "unit": "iter/sec",
            "range": "stddev: 0.00007521436016894485",
            "extra": "mean: 45.79235500000086 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 2.763424924850929,
            "unit": "iter/sec",
            "range": "stddev: 0.02217987296717922",
            "extra": "mean: 361.8697910000013 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "3576c9da910e373fa696beab3dea9ed4368ec159",
          "message": "Merge pull request #181 from QILPCM-IFLP-CONICET/improve_dashboard\n\nimprove dashboard",
          "timestamp": "2026-12-05T21:38:08-03:00",
          "tree_id": "537c9c3d636af16e5cadea8c63f2e5bed89ee9e7",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/3576c9da910e373fa696beab3dea9ed4368ec159"
        },
        "date": 1796517529159,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 850.6761504866787,
            "unit": "iter/sec",
            "range": "stddev: 0.00002265856624417573",
            "extra": "mean: 1.1755354836595477 msec\nrounds: 306"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 576.0429718837123,
            "unit": "iter/sec",
            "range": "stddev: 0.000023701881566583177",
            "extra": "mean: 1.7359816000009687 msec\nrounds: 10"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 2026.807912656362,
            "unit": "iter/sec",
            "range": "stddev: 0.00002044625620792748",
            "extra": "mean: 493.3866666670876 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 189.73955826436102,
            "unit": "iter/sec",
            "range": "stddev: 0.00003203134153088548",
            "extra": "mean: 5.270382250003536 msec\nrounds: 4"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 95.06379652166437,
            "unit": "iter/sec",
            "range": "stddev: 0.00022229780029654308",
            "extra": "mean: 10.519251666664786 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 21.341116447984923,
            "unit": "iter/sec",
            "range": "stddev: 0.0003607603198919282",
            "extra": "mean: 46.85790466667091 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 2.6170173212246532,
            "unit": "iter/sec",
            "range": "stddev: 0.03907257566749648",
            "extra": "mean: 382.11439866666313 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 14.297416448745299,
            "unit": "iter/sec",
            "range": "stddev: 0.0020915037335555936",
            "extra": "mean: 69.94270633333599 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.966011111343942,
            "unit": "iter/sec",
            "range": "stddev: 0.0004888478199401701",
            "extra": "mean: 337.1531536666718 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 433.691944166499,
            "unit": "iter/sec",
            "range": "stddev: 0.00006600502381012418",
            "extra": "mean: 2.3057841250011535 msec\nrounds: 8"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 45.46724045920089,
            "unit": "iter/sec",
            "range": "stddev: 0.0005369952049615081",
            "extra": "mean: 21.993857333332773 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 51.15446679524681,
            "unit": "iter/sec",
            "range": "stddev: 0.000029799744498856865",
            "extra": "mean: 19.548635000001962 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 44.38723029098452,
            "unit": "iter/sec",
            "range": "stddev: 0.00011688405298956082",
            "extra": "mean: 22.529001999998854 msec\nrounds: 3"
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
          "id": "602af37205778b2e27f84ba3eac08bb5d0202b8b",
          "message": "fix documentation",
          "timestamp": "2026-12-05T23:47:36-03:00",
          "tree_id": "f3e01c748ce2429a6708d920da9e50dd86b6fb70",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/602af37205778b2e27f84ba3eac08bb5d0202b8b"
        },
        "date": 1796525301344,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 1104.5270643135718,
            "unit": "iter/sec",
            "range": "stddev: 0.00002211912980946069",
            "extra": "mean: 905.364868194939 usec\nrounds: 349"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 693.5741052716561,
            "unit": "iter/sec",
            "range": "stddev: 0.00001935444947196026",
            "extra": "mean: 1.4418070000008498 msec\nrounds: 12"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 2433.6829508181086,
            "unit": "iter/sec",
            "range": "stddev: 0.000032544815131790705",
            "extra": "mean: 410.89986666662526 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 230.85205693567366,
            "unit": "iter/sec",
            "range": "stddev: 0.00006961874302464304",
            "extra": "mean: 4.331778600000291 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 122.3067941995252,
            "unit": "iter/sec",
            "range": "stddev: 0.00018077420004133005",
            "extra": "mean: 8.1761606666646 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 25.960393283689097,
            "unit": "iter/sec",
            "range": "stddev: 0.0004755351287641181",
            "extra": "mean: 38.52021766666761 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 3.24692931536079,
            "unit": "iter/sec",
            "range": "stddev: 0.02498267175695807",
            "extra": "mean: 307.9832983333309 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 16.815739128246673,
            "unit": "iter/sec",
            "range": "stddev: 0.0002107139765910708",
            "extra": "mean: 59.46809666666534 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 3.596869895910468,
            "unit": "iter/sec",
            "range": "stddev: 0.0006057683529206816",
            "extra": "mean: 278.0195083333344 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 517.9859692562773,
            "unit": "iter/sec",
            "range": "stddev: 0.000017896759398158685",
            "extra": "mean: 1.9305542222230405 msec\nrounds: 9"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 56.89220094211396,
            "unit": "iter/sec",
            "range": "stddev: 0.00003930566413803538",
            "extra": "mean: 17.57710166666726 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 61.665616672501784,
            "unit": "iter/sec",
            "range": "stddev: 0.00026414558586786407",
            "extra": "mean: 16.216492333334998 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 53.99139193641204,
            "unit": "iter/sec",
            "range": "stddev: 0.00014416659771618293",
            "extra": "mean: 18.521471000002048 msec\nrounds: 3"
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
          "id": "41413f06538c652b0d2d47336ecd165c5b28aebd",
          "message": "adjust path",
          "timestamp": "2026-12-05T23:51:35-03:00",
          "tree_id": "1ecaba074933ac1b3163600682dfeafecb6ad02c",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/41413f06538c652b0d2d47336ecd165c5b28aebd"
        },
        "date": 1796525531100,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 1236.0308468419992,
            "unit": "iter/sec",
            "range": "stddev: 0.000012956854695066496",
            "extra": "mean: 809.0412974360252 usec\nrounds: 390"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 776.978590540621,
            "unit": "iter/sec",
            "range": "stddev: 0.00004303045936328321",
            "extra": "mean: 1.287036750014181 msec\nrounds: 12"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 2806.5327850611106,
            "unit": "iter/sec",
            "range": "stddev: 0.000021689151588893075",
            "extra": "mean: 356.31153333497423 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 266.51505868726986,
            "unit": "iter/sec",
            "range": "stddev: 0.00006934896868127507",
            "extra": "mean: 3.7521331999982976 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 137.69600797232937,
            "unit": "iter/sec",
            "range": "stddev: 0.00023743507676126123",
            "extra": "mean: 7.262374666671197 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 28.721340840856833,
            "unit": "iter/sec",
            "range": "stddev: 0.0005945600159696195",
            "extra": "mean: 34.817316000006336 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 3.31357668095449,
            "unit": "iter/sec",
            "range": "stddev: 0.04257384870857686",
            "extra": "mean: 301.7887003333044 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 20.015753465486984,
            "unit": "iter/sec",
            "range": "stddev: 0.0003813061478954979",
            "extra": "mean: 49.96064733332636 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 4.308085261625833,
            "unit": "iter/sec",
            "range": "stddev: 0.0007351608952265172",
            "extra": "mean: 232.1216826666538 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 599.8761015934418,
            "unit": "iter/sec",
            "range": "stddev: 0.00001639312489914841",
            "extra": "mean: 1.6670108999903732 msec\nrounds: 10"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 60.85189365114409,
            "unit": "iter/sec",
            "range": "stddev: 0.000426509481928286",
            "extra": "mean: 16.433342333319462 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 67.4284477969105,
            "unit": "iter/sec",
            "range": "stddev: 0.00009664972261327846",
            "extra": "mean: 14.830535666665886 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 58.71510793549029,
            "unit": "iter/sec",
            "range": "stddev: 0.0002489560956015602",
            "extra": "mean: 17.031391666667634 msec\nrounds: 3"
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
          "id": "423a9566bccae14ad663b74eb95ca6ed73ad5530",
          "message": "improve input control in _to_wolfram",
          "timestamp": "2026-12-05T23:53:10-03:00",
          "tree_id": "ca8b086a0f40f46128262382ed0217f41b9a7eed",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/423a9566bccae14ad663b74eb95ca6ed73ad5530"
        },
        "date": 1796525631099,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 842.1805636009951,
            "unit": "iter/sec",
            "range": "stddev: 0.000019084130823706268",
            "extra": "mean: 1.187393824103706 msec\nrounds: 307"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 564.3111248120232,
            "unit": "iter/sec",
            "range": "stddev: 0.00004510068854145796",
            "extra": "mean: 1.7720721000017647 msec\nrounds: 10"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1999.5418383071953,
            "unit": "iter/sec",
            "range": "stddev: 0.000026031831925169628",
            "extra": "mean: 500.1145666682305 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 187.06024766295658,
            "unit": "iter/sec",
            "range": "stddev: 0.00005458093043986431",
            "extra": "mean: 5.345871250003853 msec\nrounds: 4"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 100.8051746118594,
            "unit": "iter/sec",
            "range": "stddev: 0.0006606153509022372",
            "extra": "mean: 9.920125666667445 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 21.663606080539857,
            "unit": "iter/sec",
            "range": "stddev: 0.0005934290182315556",
            "extra": "mean: 46.160366666669006 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 2.651762730061205,
            "unit": "iter/sec",
            "range": "stddev: 0.03501330239903231",
            "extra": "mean: 377.1076456666691 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 14.769111452987799,
            "unit": "iter/sec",
            "range": "stddev: 0.00010030851146243469",
            "extra": "mean: 67.7088803333324 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.9441285165013578,
            "unit": "iter/sec",
            "range": "stddev: 0.004733329905286835",
            "extra": "mean: 339.659085666663 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 439.1398063594283,
            "unit": "iter/sec",
            "range": "stddev: 0.000027751255444497863",
            "extra": "mean: 2.277179125004025 msec\nrounds: 8"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 45.646408374745604,
            "unit": "iter/sec",
            "range": "stddev: 0.0003195510609315552",
            "extra": "mean: 21.907528666664195 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 49.68440383873794,
            "unit": "iter/sec",
            "range": "stddev: 0.00026030488050208655",
            "extra": "mean: 20.127040333335344 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 44.17577978644867,
            "unit": "iter/sec",
            "range": "stddev: 0.00036399784136339607",
            "extra": "mean: 22.63683866666592 msec\nrounds: 3"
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
          "id": "115e5d66c60a3fb0989b90aa50250cceea0f4aea",
          "message": "add test coverage for join_state and other functions",
          "timestamp": "2026-12-06T00:03:59-03:00",
          "tree_id": "885609eb858651f4e5f2b6695ae805bece477cc8",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/115e5d66c60a3fb0989b90aa50250cceea0f4aea"
        },
        "date": 1796526278303,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 845.2632567862644,
            "unit": "iter/sec",
            "range": "stddev: 0.000016774837672131152",
            "extra": "mean: 1.1830633734181857 msec\nrounds: 316"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 571.5285072708488,
            "unit": "iter/sec",
            "range": "stddev: 0.000025172465574864606",
            "extra": "mean: 1.7496939999986694 msec\nrounds: 10"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1996.1054651620002,
            "unit": "iter/sec",
            "range": "stddev: 0.000023362708649629494",
            "extra": "mean: 500.975533333777 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 191.71209444493806,
            "unit": "iter/sec",
            "range": "stddev: 0.00004338529908140819",
            "extra": "mean: 5.216155000002942 msec\nrounds: 4"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 101.92434522779976,
            "unit": "iter/sec",
            "range": "stddev: 0.00004618028392045355",
            "extra": "mean: 9.81119866666802 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 21.723222424551732,
            "unit": "iter/sec",
            "range": "stddev: 0.0004310366016499417",
            "extra": "mean: 46.03368600000124 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 2.71771354295332,
            "unit": "iter/sec",
            "range": "stddev: 0.029499512402268113",
            "extra": "mean: 367.9563663333359 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 14.702245421013673,
            "unit": "iter/sec",
            "range": "stddev: 0.0002463325161202821",
            "extra": "mean: 68.01682133333979 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.995768378305224,
            "unit": "iter/sec",
            "range": "stddev: 0.0007727177147372842",
            "extra": "mean: 333.80417766667375 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 441.6397133033482,
            "unit": "iter/sec",
            "range": "stddev: 0.00002409970919848596",
            "extra": "mean: 2.264289124997987 msec\nrounds: 8"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 47.863219936219025,
            "unit": "iter/sec",
            "range": "stddev: 0.00018802807152279677",
            "extra": "mean: 20.892869333332936 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 50.7135583611084,
            "unit": "iter/sec",
            "range": "stddev: 0.0008814740538864832",
            "extra": "mean: 19.71859266666816 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 44.50252254390212,
            "unit": "iter/sec",
            "range": "stddev: 0.00020066199232223259",
            "extra": "mean: 22.4706363333335 msec\nrounds: 3"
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
          "id": "d39179791c4cd118b111398057c9db4e9d0c6942",
          "message": "fix quadratic times scalar multiplication",
          "timestamp": "2026-12-06T00:26:03-03:00",
          "tree_id": "3f3c7ef751f58be47a7ec848710d89ead07d15fe",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/d39179791c4cd118b111398057c9db4e9d0c6942"
        },
        "date": 1796527606084,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 839.0841033072633,
            "unit": "iter/sec",
            "range": "stddev: 0.00003543390521508614",
            "extra": "mean: 1.191775646873161 msec\nrounds: 320"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 567.8693932199758,
            "unit": "iter/sec",
            "range": "stddev: 0.00004860216058634366",
            "extra": "mean: 1.7609682999989218 msec\nrounds: 10"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1962.6316247065004,
            "unit": "iter/sec",
            "range": "stddev: 0.000023772855372179302",
            "extra": "mean: 509.51996666697147 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 183.35101295475314,
            "unit": "iter/sec",
            "range": "stddev: 0.00003072032990270416",
            "extra": "mean: 5.454019500000129 msec\nrounds: 4"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 95.85233219751369,
            "unit": "iter/sec",
            "range": "stddev: 0.0002590607816216729",
            "extra": "mean: 10.432714333328855 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 21.725733056835793,
            "unit": "iter/sec",
            "range": "stddev: 0.0008175494813717471",
            "extra": "mean: 46.028366333321934 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 2.7116578918170444,
            "unit": "iter/sec",
            "range": "stddev: 0.03012791738106223",
            "extra": "mean: 368.77808333333445 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 14.582941791474182,
            "unit": "iter/sec",
            "range": "stddev: 0.0008004340386578955",
            "extra": "mean: 68.5732696666624 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.9970840530065312,
            "unit": "iter/sec",
            "range": "stddev: 0.0043517385533469455",
            "extra": "mean: 333.6576426666606 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 440.3888303088825,
            "unit": "iter/sec",
            "range": "stddev: 0.00002311990754440961",
            "extra": "mean: 2.270720624995448 msec\nrounds: 8"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 47.41545768575907,
            "unit": "iter/sec",
            "range": "stddev: 0.00020042867936663229",
            "extra": "mean: 21.090168666669722 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 52.10367004703371,
            "unit": "iter/sec",
            "range": "stddev: 0.0000643102872214478",
            "extra": "mean: 19.192506000005476 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 45.093402641296855,
            "unit": "iter/sec",
            "range": "stddev: 0.000020346583091155002",
            "extra": "mean: 22.176192999997586 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "4704cc21b8959969fabeb9c0876a48d5304f4bee",
          "message": "Merge pull request #182 from QILPCM-IFLP-CONICET/fix_quadratic_arithemetic\n\nfix quadratic arithmetic. Remove dead code.",
          "timestamp": "2026-12-06T01:10:39-03:00",
          "tree_id": "1ad79191f178751527300193449d65262d8ef364",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/4704cc21b8959969fabeb9c0876a48d5304f4bee"
        },
        "date": 1796530283328,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 733.2873459339124,
            "unit": "iter/sec",
            "range": "stddev: 0.000022413141496868717",
            "extra": "mean: 1.3637218827585293 msec\nrounds: 290"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 399.8594893752519,
            "unit": "iter/sec",
            "range": "stddev: 0.000050160410496282454",
            "extra": "mean: 2.5008785000011358 msec\nrounds: 8"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1278.4876343630542,
            "unit": "iter/sec",
            "range": "stddev: 0.00014937693181715965",
            "extra": "mean: 782.1741666654466 usec\nrounds: 24"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 131.95542545727906,
            "unit": "iter/sec",
            "range": "stddev: 0.000010073803119353771",
            "extra": "mean: 7.578316666666751 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 72.07587802473151,
            "unit": "iter/sec",
            "range": "stddev: 0.0006053028953374714",
            "extra": "mean: 13.87426733333541 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 13.43748242209368,
            "unit": "iter/sec",
            "range": "stddev: 0.00366224350109082",
            "extra": "mean: 74.41870199999794 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.7864058214845275,
            "unit": "iter/sec",
            "range": "stddev: 0.020366704134285537",
            "extra": "mean: 559.7832183333272 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 11.069054933830778,
            "unit": "iter/sec",
            "range": "stddev: 0.00023125443140489292",
            "extra": "mean: 90.34194933333121 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.3267433078280724,
            "unit": "iter/sec",
            "range": "stddev: 0.0006255741703457767",
            "extra": "mean: 429.78526966666664 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 240.3165295522799,
            "unit": "iter/sec",
            "range": "stddev: 0.00010294914591180188",
            "extra": "mean: 4.161178600003268 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 30.45000633208412,
            "unit": "iter/sec",
            "range": "stddev: 0.0002387215175623701",
            "extra": "mean: 32.84071566666095 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 33.87602078754075,
            "unit": "iter/sec",
            "range": "stddev: 0.00018164953303138038",
            "extra": "mean: 29.519405666671144 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 29.944227080408922,
            "unit": "iter/sec",
            "range": "stddev: 0.0002678656872834595",
            "extra": "mean: 33.39541866666688 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "06270203362a7ea58122862e7e8806fb1fc41f48",
          "message": "Merge pull request #183 from QILPCM-IFLP-CONICET/arithmetic_with_gibbs\n\narithmetic_with_gibbs",
          "timestamp": "2026-12-06T09:00:11-03:00",
          "tree_id": "6386ce127fdbb3f2260ea4dc8c40eecda4cffb1b",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/06270203362a7ea58122862e7e8806fb1fc41f48"
        },
        "date": 1796558453725,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 732.1009032788354,
            "unit": "iter/sec",
            "range": "stddev: 0.00004739465145477786",
            "extra": "mean: 1.365931930313614 msec\nrounds: 287"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 409.0883058017677,
            "unit": "iter/sec",
            "range": "stddev: 0.00002726815615839793",
            "extra": "mean: 2.4444599999995376 msec\nrounds: 8"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1357.0180301227215,
            "unit": "iter/sec",
            "range": "stddev: 0.00003264422337300292",
            "extra": "mean: 736.9098846163197 usec\nrounds: 26"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 133.06555221610074,
            "unit": "iter/sec",
            "range": "stddev: 0.00008763648925759929",
            "extra": "mean: 7.5150929999973455 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 74.74543759455199,
            "unit": "iter/sec",
            "range": "stddev: 0.0008303830019836804",
            "extra": "mean: 13.378742999999341 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 14.183531196508554,
            "unit": "iter/sec",
            "range": "stddev: 0.0002000008902500933",
            "extra": "mean: 70.5043043333357 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.902111034662646,
            "unit": "iter/sec",
            "range": "stddev: 0.023867850015352698",
            "extra": "mean: 525.7316643333378 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 11.203762283127878,
            "unit": "iter/sec",
            "range": "stddev: 0.0008624466912575669",
            "extra": "mean: 89.25573166666823 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.3075471771751577,
            "unit": "iter/sec",
            "range": "stddev: 0.011248855232766084",
            "extra": "mean: 433.3605873333326 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 244.4740073279897,
            "unit": "iter/sec",
            "range": "stddev: 0.00006981000478850683",
            "extra": "mean: 4.090414399999531 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 31.282941915431568,
            "unit": "iter/sec",
            "range": "stddev: 0.0002592522969585168",
            "extra": "mean: 31.966302999997254 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 34.841636284952195,
            "unit": "iter/sec",
            "range": "stddev: 0.0000406280685304469",
            "extra": "mean: 28.701292666667655 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 30.515844100897837,
            "unit": "iter/sec",
            "range": "stddev: 0.0004419261588226181",
            "extra": "mean: 32.76986200000209 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "fe2cdc922ef85d2bef540dc0d1f17db546c91257",
          "message": "Merge pull request #184 from QILPCM-IFLP-CONICET/normalize_mix_states_conversions\n\nfix normalization on mixed states",
          "timestamp": "2026-12-06T09:54:32-03:00",
          "tree_id": "13027be6fdeec7448adf98c861553b29c63e4f21",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/fe2cdc922ef85d2bef540dc0d1f17db546c91257"
        },
        "date": 1796561717017,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 726.4031211048789,
            "unit": "iter/sec",
            "range": "stddev: 0.00001734719304180712",
            "extra": "mean: 1.376646067377812 msec\nrounds: 282"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 394.83128341075155,
            "unit": "iter/sec",
            "range": "stddev: 0.0000171236752568852",
            "extra": "mean: 2.5327273749979895 msec\nrounds: 8"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1265.3364276508592,
            "unit": "iter/sec",
            "range": "stddev: 0.000030016213010007228",
            "extra": "mean: 790.3036521729914 usec\nrounds: 23"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 127.07520696210638,
            "unit": "iter/sec",
            "range": "stddev: 0.00019851720403137927",
            "extra": "mean: 7.869355666665948 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 67.09110137395527,
            "unit": "iter/sec",
            "range": "stddev: 0.0005402736079555739",
            "extra": "mean: 14.90510633334452 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 13.155954175901927,
            "unit": "iter/sec",
            "range": "stddev: 0.0006795160586388448",
            "extra": "mean: 76.01121033331992 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.889600413305538,
            "unit": "iter/sec",
            "range": "stddev: 0.035640742657455426",
            "extra": "mean: 529.2124159999881 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 11.200718518625681,
            "unit": "iter/sec",
            "range": "stddev: 0.00041073558153291857",
            "extra": "mean: 89.27998666666781 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.3365804748057015,
            "unit": "iter/sec",
            "range": "stddev: 0.0007415217534899344",
            "extra": "mean: 427.9758436666536 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 245.38710281790662,
            "unit": "iter/sec",
            "range": "stddev: 0.00006396078791428836",
            "extra": "mean: 4.075193799985755 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 31.05688569665603,
            "unit": "iter/sec",
            "range": "stddev: 0.00018746083976847733",
            "extra": "mean: 32.19897866667528 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 34.476339284825045,
            "unit": "iter/sec",
            "range": "stddev: 0.00014689325578054433",
            "extra": "mean: 29.00539966666808 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 30.784621185385433,
            "unit": "iter/sec",
            "range": "stddev: 0.00035084485140435495",
            "extra": "mean: 32.48375199999979 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "9e21f3b0993156e5a3c59d4022af382beac9b6b3",
          "message": "Merge pull request #185 from QILPCM-IFLP-CONICET/remove_dead_mul_in_proddo\n\ncleanup dead code in Product and ProductDensityOperator arithmetic",
          "timestamp": "2026-12-06T10:14:22-03:00",
          "tree_id": "ddc7f0fabee73ef070a0eb413e082a59a80e4d51",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/9e21f3b0993156e5a3c59d4022af382beac9b6b3"
        },
        "date": 1796562903466,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 1081.4166252518978,
            "unit": "iter/sec",
            "range": "stddev: 0.00004078441489847521",
            "extra": "mean: 924.7129891008166 usec\nrounds: 367"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 685.1302806619469,
            "unit": "iter/sec",
            "range": "stddev: 0.00003618679292335831",
            "extra": "mean: 1.4595764166690135 msec\nrounds: 12"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 2423.184838675866,
            "unit": "iter/sec",
            "range": "stddev: 0.000024150078332796542",
            "extra": "mean: 412.68003333433023 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 226.64184908190143,
            "unit": "iter/sec",
            "range": "stddev: 0.00029936425091308446",
            "extra": "mean: 4.412247800001978 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 119.65799829559627,
            "unit": "iter/sec",
            "range": "stddev: 0.00031593172799978614",
            "extra": "mean: 8.357151333332999 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 26.315206384116056,
            "unit": "iter/sec",
            "range": "stddev: 0.00013813758940850132",
            "extra": "mean: 38.00084199999295 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 3.3231027369390373,
            "unit": "iter/sec",
            "range": "stddev: 0.024956138358574895",
            "extra": "mean: 300.9235883333285 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 17.037191507573194,
            "unit": "iter/sec",
            "range": "stddev: 0.00016076558525037426",
            "extra": "mean: 58.69512000000062 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 3.593423609333546,
            "unit": "iter/sec",
            "range": "stddev: 0.0018755714227837873",
            "extra": "mean: 278.28614400000146 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 513.0559923650004,
            "unit": "iter/sec",
            "range": "stddev: 0.00004099890800229589",
            "extra": "mean: 1.9491050000027599 msec\nrounds: 10"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 57.687718190592726,
            "unit": "iter/sec",
            "range": "stddev: 0.00008204258709153499",
            "extra": "mean: 17.33471233332769 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 62.8007633223504,
            "unit": "iter/sec",
            "range": "stddev: 0.00006771445757135724",
            "extra": "mean: 15.923373333331863 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 54.81408842666621,
            "unit": "iter/sec",
            "range": "stddev: 0.00008033548335998556",
            "extra": "mean: 18.243484999989807 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "f0a574e7b5e4890a238b4f6012b1d1f9a8e41f98",
          "message": "Merge pull request #186 from QILPCM-IFLP-CONICET/compute_t_score\n\nfix t-score issues. Start handlign doctests",
          "timestamp": "2026-12-06T10:51:41-03:00",
          "tree_id": "3bc8c272563a0a3b68f8c2e935b421149d270802",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/f0a574e7b5e4890a238b4f6012b1d1f9a8e41f98"
        },
        "date": 1796565147967,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 719.9110064011267,
            "unit": "iter/sec",
            "range": "stddev: 0.00006577991056722226",
            "extra": "mean: 1.3890605798611875 msec\nrounds: 288"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 405.3450623979272,
            "unit": "iter/sec",
            "range": "stddev: 0.000029684758688914992",
            "extra": "mean: 2.4670338750008014 msec\nrounds: 8"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1347.558686882703,
            "unit": "iter/sec",
            "range": "stddev: 0.000030762800606965165",
            "extra": "mean: 742.0827083333137 usec\nrounds: 24"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 131.13068746573774,
            "unit": "iter/sec",
            "range": "stddev: 0.00012761875951508087",
            "extra": "mean: 7.625980000000254 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 70.6146418471148,
            "unit": "iter/sec",
            "range": "stddev: 0.0002551083726555982",
            "extra": "mean: 14.161369000002347 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 14.045377412072284,
            "unit": "iter/sec",
            "range": "stddev: 0.00028410665475248157",
            "extra": "mean: 71.19780200000037 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.9009199969951718,
            "unit": "iter/sec",
            "range": "stddev: 0.02501668770163148",
            "extra": "mean: 526.0610660000017 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 11.142485295837961,
            "unit": "iter/sec",
            "range": "stddev: 0.0007458949631670051",
            "extra": "mean: 89.74658466666578 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.3357376534347907,
            "unit": "iter/sec",
            "range": "stddev: 0.002318074478105654",
            "extra": "mean: 428.13027333333525 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 240.9294402475474,
            "unit": "iter/sec",
            "range": "stddev: 0.00021493485442027722",
            "extra": "mean: 4.150592800002073 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 30.762252628296753,
            "unit": "iter/sec",
            "range": "stddev: 0.0004528045625302928",
            "extra": "mean: 32.50737233332993 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 33.90788779866438,
            "unit": "iter/sec",
            "range": "stddev: 0.00025655906152064384",
            "extra": "mean: 29.491662999999352 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 30.216339624650487,
            "unit": "iter/sec",
            "range": "stddev: 0.00029412850799250895",
            "extra": "mean: 33.09467699999639 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "cf2096f55f09ccfce42b748b4c056e765398e0ee",
          "message": "Merge pull request #187 from QILPCM-IFLP-CONICET/fix_sign_sy\n\nfix Sy sign",
          "timestamp": "2026-12-06T11:05:41-03:00",
          "tree_id": "4de8e944ef07dd7f3b6df9e5606ae5f3176b407e",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/cf2096f55f09ccfce42b748b4c056e765398e0ee"
        },
        "date": 1796565979072,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 850.8816732194126,
            "unit": "iter/sec",
            "range": "stddev: 0.00007104166758186541",
            "extra": "mean: 1.1752515437503552 msec\nrounds: 320"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 571.0856263516661,
            "unit": "iter/sec",
            "range": "stddev: 0.00003498090388358378",
            "extra": "mean: 1.7510508999997398 msec\nrounds: 10"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 2009.4765574801174,
            "unit": "iter/sec",
            "range": "stddev: 0.000020393851337695242",
            "extra": "mean: 497.64203333329726 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 192.53088002782124,
            "unit": "iter/sec",
            "range": "stddev: 0.000018601877844184412",
            "extra": "mean: 5.193972000000713 msec\nrounds: 4"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 94.92619488346973,
            "unit": "iter/sec",
            "range": "stddev: 0.00007088891673665062",
            "extra": "mean: 10.534500000000927 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 22.07797747357527,
            "unit": "iter/sec",
            "range": "stddev: 0.00012975166431552842",
            "extra": "mean: 45.29400399999872 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 2.7494898777488923,
            "unit": "iter/sec",
            "range": "stddev: 0.025645286316678183",
            "extra": "mean: 363.70383033333314 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 14.789557318378694,
            "unit": "iter/sec",
            "range": "stddev: 0.00028050808082782176",
            "extra": "mean: 67.61527600000032 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.996293174850512,
            "unit": "iter/sec",
            "range": "stddev: 0.0014019398631014356",
            "extra": "mean: 333.745712333337 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 440.5654856265834,
            "unit": "iter/sec",
            "range": "stddev: 0.000022578902696524046",
            "extra": "mean: 2.2698101249982727 msec\nrounds: 8"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 47.57900724117753,
            "unit": "iter/sec",
            "range": "stddev: 0.0001944958828479446",
            "extra": "mean: 21.017672666665987 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 51.67525136134194,
            "unit": "iter/sec",
            "range": "stddev: 0.00021593069111989629",
            "extra": "mean: 19.35162333333314 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 45.53914891338849,
            "unit": "iter/sec",
            "range": "stddev: 0.00005050801304170367",
            "extra": "mean: 21.959127999996515 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "7949db5456b24023f4fdc2ecaafef239d05b1dfe",
          "message": "Merge pull request #188 from QILPCM-IFLP-CONICET/test_sp_utils\n\nadd test for qalma.scalarprod.utils",
          "timestamp": "2026-12-06T11:39:14-03:00",
          "tree_id": "290f8a42337b2e309aa6783fd30b3b5fa98ac98d",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/7949db5456b24023f4fdc2ecaafef239d05b1dfe"
        },
        "date": 1796567997899,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 851.7486444143076,
            "unit": "iter/sec",
            "range": "stddev: 0.000015760883654957493",
            "extra": "mean: 1.1740552879748172 msec\nrounds: 316"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 576.1433002051297,
            "unit": "iter/sec",
            "range": "stddev: 0.000022334846611989044",
            "extra": "mean: 1.73567930000047 msec\nrounds: 10"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 2038.065077318386,
            "unit": "iter/sec",
            "range": "stddev: 0.000018483587453740064",
            "extra": "mean: 490.6614666670823 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 190.03188687570776,
            "unit": "iter/sec",
            "range": "stddev: 0.00004410826589741303",
            "extra": "mean: 5.262274749995299 msec\nrounds: 4"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 97.51468863755781,
            "unit": "iter/sec",
            "range": "stddev: 0.00040696947751555994",
            "extra": "mean: 10.254865333332456 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 21.7511548830042,
            "unit": "iter/sec",
            "range": "stddev: 0.0005073094698938275",
            "extra": "mean: 45.97457033333777 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 2.610634820367892,
            "unit": "iter/sec",
            "range": "stddev: 0.04372351507431568",
            "extra": "mean: 383.0485950000006 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 14.718702703749964,
            "unit": "iter/sec",
            "range": "stddev: 0.0001434876183947998",
            "extra": "mean: 67.94077033332731 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.9780940898867865,
            "unit": "iter/sec",
            "range": "stddev: 0.001131910869193422",
            "extra": "mean: 335.78522700000235 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 438.1111582200412,
            "unit": "iter/sec",
            "range": "stddev: 0.000055310472075636866",
            "extra": "mean: 2.2825257500009855 msec\nrounds: 8"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 46.40148014534157,
            "unit": "iter/sec",
            "range": "stddev: 0.0004275289037151861",
            "extra": "mean: 21.55103666666965 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 50.8438804585153,
            "unit": "iter/sec",
            "range": "stddev: 0.00008123792828425633",
            "extra": "mean: 19.668050333332115 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 44.01431633127677,
            "unit": "iter/sec",
            "range": "stddev: 0.00012439799789061614",
            "extra": "mean: 22.71988033333135 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "1975d0cba1cad9ae9b0c184c6f13874a99f1383e",
          "message": "Merge pull request #189 from QILPCM-IFLP-CONICET/sp_for_Qobj\n\nhandle Qobj in scalar products",
          "timestamp": "2026-12-06T12:07:50-03:00",
          "tree_id": "be997b74f837c3900a26f363380c08e2526f184f",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/1975d0cba1cad9ae9b0c184c6f13874a99f1383e"
        },
        "date": 1796569719897,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 1091.6875448597093,
            "unit": "iter/sec",
            "range": "stddev: 0.000022467278129234155",
            "extra": "mean: 916.0130155451285 usec\nrounds: 386"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 684.2963845039135,
            "unit": "iter/sec",
            "range": "stddev: 0.00003052390989440389",
            "extra": "mean: 1.4613550833312654 msec\nrounds: 12"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 2379.589216272883,
            "unit": "iter/sec",
            "range": "stddev: 0.000025787793320258873",
            "extra": "mean: 420.2405999999807 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 227.64426340526785,
            "unit": "iter/sec",
            "range": "stddev: 0.00006702601876362172",
            "extra": "mean: 4.392818800005216 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 120.46865196862464,
            "unit": "iter/sec",
            "range": "stddev: 0.0001975576781130088",
            "extra": "mean: 8.300914666667344 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 25.528853821088305,
            "unit": "iter/sec",
            "range": "stddev: 0.00014010064293394205",
            "extra": "mean: 39.17136300000834 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 3.199106833258784,
            "unit": "iter/sec",
            "range": "stddev: 0.029700161103181032",
            "extra": "mean: 312.58724766667 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 16.754480529258185,
            "unit": "iter/sec",
            "range": "stddev: 0.0010669480767559862",
            "extra": "mean: 59.68552699999918 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 3.5777138480064776,
            "unit": "iter/sec",
            "range": "stddev: 0.0009124372579087474",
            "extra": "mean: 279.50810000000575 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 506.096864577381,
            "unit": "iter/sec",
            "range": "stddev: 0.000017302199659112585",
            "extra": "mean: 1.9759063333361204 msec\nrounds: 9"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 54.8095418662331,
            "unit": "iter/sec",
            "range": "stddev: 0.0010043400818481112",
            "extra": "mean: 18.24499833332993 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 61.66645073132033,
            "unit": "iter/sec",
            "range": "stddev: 0.000354932157017731",
            "extra": "mean: 16.216272999997727 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 53.70086491689199,
            "unit": "iter/sec",
            "range": "stddev: 0.0000583867734146165",
            "extra": "mean: 18.621673999992556 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "b52316c37f108928728e70cbe9297de38f719dfe",
          "message": "Merge pull request #190 from QILPCM-IFLP-CONICET/inout_tests\n\nadd missing inout tests",
          "timestamp": "2026-12-06T12:23:07-03:00",
          "tree_id": "1b4a5b1b605e4d579dd31bf93e41c976ff8fff6f",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/b52316c37f108928728e70cbe9297de38f719dfe"
        },
        "date": 1796570632746,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 1337.0137560410137,
            "unit": "iter/sec",
            "range": "stddev: 0.000018409224108228702",
            "extra": "mean: 747.9354610090671 usec\nrounds: 436"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 847.9269718330166,
            "unit": "iter/sec",
            "range": "stddev: 0.00004130858519320805",
            "extra": "mean: 1.1793468461537882 msec\nrounds: 13"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 2844.6011461483527,
            "unit": "iter/sec",
            "range": "stddev: 0.00017073638876415994",
            "extra": "mean: 351.54313333312837 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 288.1417288484515,
            "unit": "iter/sec",
            "range": "stddev: 0.00004030891375207837",
            "extra": "mean: 3.470514333333341 msec\nrounds: 6"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 144.1562792456887,
            "unit": "iter/sec",
            "range": "stddev: 0.00028972030832891945",
            "extra": "mean: 6.936916000000792 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 31.657530690235276,
            "unit": "iter/sec",
            "range": "stddev: 0.00016095190443243573",
            "extra": "mean: 31.58806066666623 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 3.5619871174894677,
            "unit": "iter/sec",
            "range": "stddev: 0.0408483263156697",
            "extra": "mean: 280.7421719999965 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 20.982347928370057,
            "unit": "iter/sec",
            "range": "stddev: 0.00027249116572732464",
            "extra": "mean: 47.65910866666682 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 4.526343937297836,
            "unit": "iter/sec",
            "range": "stddev: 0.0034514157533691706",
            "extra": "mean: 220.92885866666734 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 638.4864296091397,
            "unit": "iter/sec",
            "range": "stddev: 0.00007687085567084321",
            "extra": "mean: 1.5662040000007 msec\nrounds: 12"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 54.68151208962391,
            "unit": "iter/sec",
            "range": "stddev: 0.0029355655537054623",
            "extra": "mean: 18.28771666666758 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 67.3163970513959,
            "unit": "iter/sec",
            "range": "stddev: 0.00007868526083261851",
            "extra": "mean: 14.855221666669157 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 56.49106644626908,
            "unit": "iter/sec",
            "range": "stddev: 0.0004272776912378299",
            "extra": "mean: 17.701913999997505 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "aa557ec776f4ba321c0a7cdab802c5b1ba3c5c56",
          "message": "Merge pull request #192 from QILPCM-IFLP-CONICET/fix_tolerance_in_LI_test\n\nuse relative tolerance in linear independence check",
          "timestamp": "2026-12-06T12:32:03-03:00",
          "tree_id": "b20bdbe1d4e3a3b24adae0c2a5ed8e09cc7390b3",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/aa557ec776f4ba321c0a7cdab802c5b1ba3c5c56"
        },
        "date": 1796571155764,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 1346.244892801086,
            "unit": "iter/sec",
            "range": "stddev: 0.000013203822378278215",
            "extra": "mean: 742.8069033705553 usec\nrounds: 445"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 883.7387400640152,
            "unit": "iter/sec",
            "range": "stddev: 0.000022324501123529607",
            "extra": "mean: 1.1315561428568393 msec\nrounds: 14"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 3262.802775851985,
            "unit": "iter/sec",
            "range": "stddev: 0.00002370985436918944",
            "extra": "mean: 306.48496666761577 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 299.6810644269923,
            "unit": "iter/sec",
            "range": "stddev: 0.00005435630463556908",
            "extra": "mean: 3.3368808333354614 msec\nrounds: 6"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 155.1640536607904,
            "unit": "iter/sec",
            "range": "stddev: 0.00013768402833061762",
            "extra": "mean: 6.444791666671297 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 32.754127181064405,
            "unit": "iter/sec",
            "range": "stddev: 0.0005559367514098529",
            "extra": "mean: 30.530503666668096 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 3.9671851634416098,
            "unit": "iter/sec",
            "range": "stddev: 0.026344558538312805",
            "extra": "mean: 252.06789166666493 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 22.290852123327586,
            "unit": "iter/sec",
            "range": "stddev: 0.0001866056732388295",
            "extra": "mean: 44.86145233333142 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 4.865150956779681,
            "unit": "iter/sec",
            "range": "stddev: 0.0007345449448081427",
            "extra": "mean: 205.54346799999715 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 688.1419324853658,
            "unit": "iter/sec",
            "range": "stddev: 0.000010902777679636835",
            "extra": "mean: 1.4531885833323581 msec\nrounds: 12"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 70.28197126874005,
            "unit": "iter/sec",
            "range": "stddev: 0.0002004602683680169",
            "extra": "mean: 14.228399999997995 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 75.99025561756835,
            "unit": "iter/sec",
            "range": "stddev: 0.00007069310492463666",
            "extra": "mean: 13.159581999995376 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 65.91586735987457,
            "unit": "iter/sec",
            "range": "stddev: 0.0000792543540846694",
            "extra": "mean: 15.17085399999966 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "3559ff712d7d590af1c6945656eab83ba9c8823f",
          "message": "Merge pull request #191 from QILPCM-IFLP-CONICET/paulu_convensions\n\nImproving codification enconding in Pauli strings",
          "timestamp": "2026-12-06T12:32:22-03:00",
          "tree_id": "a5ec963adafeaa3f1434b4b33dcef8647d06638b",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/3559ff712d7d590af1c6945656eab83ba9c8823f"
        },
        "date": 1796571206162,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 728.6580757242427,
            "unit": "iter/sec",
            "range": "stddev: 0.000019856325659570187",
            "extra": "mean: 1.372385805243508 msec\nrounds: 267"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 404.78268963001653,
            "unit": "iter/sec",
            "range": "stddev: 0.00002545043566028749",
            "extra": "mean: 2.470461375001065 msec\nrounds: 8"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1328.9469609169964,
            "unit": "iter/sec",
            "range": "stddev: 0.00003228342072155183",
            "extra": "mean: 752.4754782613617 usec\nrounds: 23"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 132.5964037734061,
            "unit": "iter/sec",
            "range": "stddev: 0.00009149977036265768",
            "extra": "mean: 7.541682666664921 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 69.07635064297105,
            "unit": "iter/sec",
            "range": "stddev: 0.00017944166787331396",
            "extra": "mean: 14.476734666667804 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 13.950573934982254,
            "unit": "iter/sec",
            "range": "stddev: 0.0005084222022134469",
            "extra": "mean: 71.6816386666655 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.8820912315932206,
            "unit": "iter/sec",
            "range": "stddev: 0.02937143694559565",
            "extra": "mean: 531.3238716666693 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 11.104183827720144,
            "unit": "iter/sec",
            "range": "stddev: 0.0003135594037052369",
            "extra": "mean: 90.05614599999963 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.307497512302321,
            "unit": "iter/sec",
            "range": "stddev: 0.0033904410422148884",
            "extra": "mean: 433.3699146666656 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 244.3254438367586,
            "unit": "iter/sec",
            "range": "stddev: 0.000015720702822356108",
            "extra": "mean: 4.092901599999266 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 30.331153716405158,
            "unit": "iter/sec",
            "range": "stddev: 0.0005917994053346739",
            "extra": "mean: 32.96940200000146 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 34.00061003894498,
            "unit": "iter/sec",
            "range": "stddev: 0.00031594061074203015",
            "extra": "mean: 29.411237000000295 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 29.40965095930129,
            "unit": "iter/sec",
            "range": "stddev: 0.0004676262143149481",
            "extra": "mean: 34.00244366666764 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "cbbbaec4910f39ecdc622243eba14b12fdd010a3",
          "message": "Merge pull request #193 from QILPCM-IFLP-CONICET/numfields\n\nensuring variational mean field optimization extend numfields to coit…",
          "timestamp": "2026-12-06T13:12:17-03:00",
          "tree_id": "346b26a4cf792a7e77de707eb33525d11c173f02",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/cbbbaec4910f39ecdc622243eba14b12fdd010a3"
        },
        "date": 1796573581527,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 730.9904772973181,
            "unit": "iter/sec",
            "range": "stddev: 0.000021993123124021908",
            "extra": "mean: 1.3680068770489153 msec\nrounds: 244"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 399.67094520163033,
            "unit": "iter/sec",
            "range": "stddev: 0.00004374469457316919",
            "extra": "mean: 2.5020582857117852 msec\nrounds: 7"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1331.5972264587529,
            "unit": "iter/sec",
            "range": "stddev: 0.00006101673705980208",
            "extra": "mean: 750.977833334332 usec\nrounds: 24"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 129.78457318269554,
            "unit": "iter/sec",
            "range": "stddev: 0.00007817540453971487",
            "extra": "mean: 7.705075999998219 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 68.35361255904662,
            "unit": "iter/sec",
            "range": "stddev: 0.00023700461704653282",
            "extra": "mean: 14.629804666668633 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 13.790664624716639,
            "unit": "iter/sec",
            "range": "stddev: 0.000327889470131415",
            "extra": "mean: 72.51282133333348 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.823517590901285,
            "unit": "iter/sec",
            "range": "stddev: 0.03697042277040464",
            "extra": "mean: 548.3906516666744 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 10.883804190828597,
            "unit": "iter/sec",
            "range": "stddev: 0.00045990096612137264",
            "extra": "mean: 91.87963899999829 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.266395721979244,
            "unit": "iter/sec",
            "range": "stddev: 0.004424826781011848",
            "extra": "mean: 441.2292126666652 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 246.27820679711076,
            "unit": "iter/sec",
            "range": "stddev: 0.00003358581668702968",
            "extra": "mean: 4.0604486000006546 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 30.66941268319911,
            "unit": "iter/sec",
            "range": "stddev: 0.0003744701461312853",
            "extra": "mean: 32.60577600000166 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 33.85528057005259,
            "unit": "iter/sec",
            "range": "stddev: 0.00017506409152627194",
            "extra": "mean: 29.537489666665806 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 29.64186725622937,
            "unit": "iter/sec",
            "range": "stddev: 0.0004766054543465408",
            "extra": "mean: 33.736066333332815 msec\nrounds: 3"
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
          "id": "d9253ca463370cb087e0b4587e9181de73c573f6",
          "message": "update docs",
          "timestamp": "2026-12-06T14:17:02-03:00",
          "tree_id": "942a162168892607b99721fa017d762c01f2b6fc",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/d9253ca463370cb087e0b4587e9181de73c573f6"
        },
        "date": 1796577463602,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 730.0421569299606,
            "unit": "iter/sec",
            "range": "stddev: 0.000028731058427607343",
            "extra": "mean: 1.3697839097474735 msec\nrounds: 277"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 404.5844884426921,
            "unit": "iter/sec",
            "range": "stddev: 0.00005024019428065448",
            "extra": "mean: 2.471671625002614 msec\nrounds: 8"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1335.4355023557525,
            "unit": "iter/sec",
            "range": "stddev: 0.00003803355884623366",
            "extra": "mean: 748.8193913041601 usec\nrounds: 23"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 132.1362843065155,
            "unit": "iter/sec",
            "range": "stddev: 0.00011284359391980894",
            "extra": "mean: 7.567944000001603 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 68.69024463894166,
            "unit": "iter/sec",
            "range": "stddev: 0.00030588955510489277",
            "extra": "mean: 14.558107999998052 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 13.654930058561085,
            "unit": "iter/sec",
            "range": "stddev: 0.0015538240790372551",
            "extra": "mean: 73.23362299999776 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.8756720204606718,
            "unit": "iter/sec",
            "range": "stddev: 0.030699380020594105",
            "extra": "mean: 533.142249333333 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 11.014826676341476,
            "unit": "iter/sec",
            "range": "stddev: 0.0017632752396913617",
            "extra": "mean: 90.78672133333517 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.3008949383783226,
            "unit": "iter/sec",
            "range": "stddev: 0.0019868504070819503",
            "extra": "mean: 434.6134990000034 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 246.7111674401121,
            "unit": "iter/sec",
            "range": "stddev: 0.00010826642597338254",
            "extra": "mean: 4.053322800001524 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 30.85738287468532,
            "unit": "iter/sec",
            "range": "stddev: 0.0005115837869286217",
            "extra": "mean: 32.40715533333116 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 34.2266562880868,
            "unit": "iter/sec",
            "range": "stddev: 0.00020435791680927643",
            "extra": "mean: 29.216993666660567 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 29.920456764896315,
            "unit": "iter/sec",
            "range": "stddev: 0.0005464519983293636",
            "extra": "mean: 33.421949666665306 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "eec6415323a1157fe890435424b22dcacf5b5a8b",
          "message": "Merge pull request #194 from QILPCM-IFLP-CONICET/numfields\n\nensuring variational mean field optimization extend numfields to coit…",
          "timestamp": "2026-12-06T14:26:06-03:00",
          "tree_id": "6cbf10ed59d2c2e81e7a4211fbfc2151aef77835",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/eec6415323a1157fe890435424b22dcacf5b5a8b"
        },
        "date": 1796578002246,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 928.2112541294027,
            "unit": "iter/sec",
            "range": "stddev: 0.000023429521011992957",
            "extra": "mean: 1.0773409561144893 msec\nrounds: 319"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 508.5416922846538,
            "unit": "iter/sec",
            "range": "stddev: 0.00005700707950312296",
            "extra": "mean: 1.9664071111012367 msec\nrounds: 9"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1800.5967692155095,
            "unit": "iter/sec",
            "range": "stddev: 0.000035687525042336945",
            "extra": "mean: 555.3714285712529 usec\nrounds: 28"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 175.30755665533223,
            "unit": "iter/sec",
            "range": "stddev: 0.00015386894544832514",
            "extra": "mean: 5.704260666675509 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 90.69172483047294,
            "unit": "iter/sec",
            "range": "stddev: 0.00022883393629776722",
            "extra": "mean: 11.026364333342068 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 20.08198282054691,
            "unit": "iter/sec",
            "range": "stddev: 0.0005565954600924767",
            "extra": "mean: 49.79587966666562 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 2.5028919143187975,
            "unit": "iter/sec",
            "range": "stddev: 0.029592711686880616",
            "extra": "mean: 399.5378283333366 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 13.852818650326393,
            "unit": "iter/sec",
            "range": "stddev: 0.0005229433743916509",
            "extra": "mean: 72.18747500000215 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 3.026695670711245,
            "unit": "iter/sec",
            "range": "stddev: 0.0009692975836834365",
            "extra": "mean: 330.3933096666469 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 363.91426180049,
            "unit": "iter/sec",
            "range": "stddev: 0.00011777088515688528",
            "extra": "mean: 2.7478999999956955 msec\nrounds: 8"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 41.51250134444729,
            "unit": "iter/sec",
            "range": "stddev: 0.00108244009954477",
            "extra": "mean: 24.08912900002254 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 42.613891199567554,
            "unit": "iter/sec",
            "range": "stddev: 0.00034397766136013444",
            "extra": "mean: 23.46652633332269 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 38.659984623389796,
            "unit": "iter/sec",
            "range": "stddev: 0.000726085065543609",
            "extra": "mean: 25.866538999991917 msec\nrounds: 3"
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
          "id": "89d452bdbefd9bcf0813149455e23c5d7be81247",
          "message": "add options",
          "timestamp": "2026-12-07T12:24:30-03:00",
          "tree_id": "72f8bb72fef3fc951bda189741b4c6fae8802895",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/89d452bdbefd9bcf0813149455e23c5d7be81247"
        },
        "date": 1796657126320,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 1126.697414004922,
            "unit": "iter/sec",
            "range": "stddev: 0.000025978485194705025",
            "extra": "mean: 887.5497427880237 usec\nrounds: 416"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 689.4500808260905,
            "unit": "iter/sec",
            "range": "stddev: 0.00002308621108248991",
            "extra": "mean: 1.4504313333342604 msec\nrounds: 12"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 2431.0085841480745,
            "unit": "iter/sec",
            "range": "stddev: 0.00002775686031295942",
            "extra": "mean: 411.35189999768807 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 235.54897609674492,
            "unit": "iter/sec",
            "range": "stddev: 0.00005418054700565447",
            "extra": "mean: 4.245401600002197 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 120.84872056456662,
            "unit": "iter/sec",
            "range": "stddev: 0.0002114116909618595",
            "extra": "mean: 8.27480833333046 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 26.93450796279293,
            "unit": "iter/sec",
            "range": "stddev: 0.00013117368553264855",
            "extra": "mean: 37.127093666659526 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 3.4271475134057527,
            "unit": "iter/sec",
            "range": "stddev: 0.022952243165483416",
            "extra": "mean: 291.7878486666723 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 17.431987575176933,
            "unit": "iter/sec",
            "range": "stddev: 0.0001552594773194424",
            "extra": "mean: 57.365804999998694 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 3.6811004426943263,
            "unit": "iter/sec",
            "range": "stddev: 0.0019780521003121146",
            "extra": "mean: 271.65789566667326 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 532.1767075732606,
            "unit": "iter/sec",
            "range": "stddev: 0.000028478284420140117",
            "extra": "mean: 1.8790750999983175 msec\nrounds: 10"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 58.07234540519952,
            "unit": "iter/sec",
            "range": "stddev: 0.000044982423172555256",
            "extra": "mean: 17.219900333325693 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 63.15017446187632,
            "unit": "iter/sec",
            "range": "stddev: 0.00012024401413352235",
            "extra": "mean: 15.835268999988255 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 55.48794452272751,
            "unit": "iter/sec",
            "range": "stddev: 0.000030915108699560384",
            "extra": "mean: 18.021932666660707 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "848e295fda0d41a9dbd891a43516ae9e212b9c9d",
          "message": "Merge pull request #195 from QILPCM-IFLP-CONICET/geometry_graph_coordinates\n\nadd missing figure",
          "timestamp": "2026-12-07T12:49:35-03:00",
          "tree_id": "1b432986b51b9988fe7a16f7e4a374acbf916ecd",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/848e295fda0d41a9dbd891a43516ae9e212b9c9d"
        },
        "date": 1796658615265,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 807.1581586508768,
            "unit": "iter/sec",
            "range": "stddev: 0.00006351170426550215",
            "extra": "mean: 1.238914566225098 msec\nrounds: 302"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 563.0313608470201,
            "unit": "iter/sec",
            "range": "stddev: 0.00005404158311638135",
            "extra": "mean: 1.7760999999993032 msec\nrounds: 10"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 2018.7681393248674,
            "unit": "iter/sec",
            "range": "stddev: 0.00002505230112800084",
            "extra": "mean: 495.3515862076305 usec\nrounds: 29"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 187.02904916487446,
            "unit": "iter/sec",
            "range": "stddev: 0.000041840726450482206",
            "extra": "mean: 5.346763000000365 msec\nrounds: 4"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 97.79832817669612,
            "unit": "iter/sec",
            "range": "stddev: 0.00007265893485523483",
            "extra": "mean: 10.225123666666983 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 21.482306195174097,
            "unit": "iter/sec",
            "range": "stddev: 0.00040044116341936547",
            "extra": "mean: 46.54993699999702 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 2.5224926868123196,
            "unit": "iter/sec",
            "range": "stddev: 0.041698226663561884",
            "extra": "mean: 396.4332603333342 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 14.524234656226431,
            "unit": "iter/sec",
            "range": "stddev: 0.0002475255365277767",
            "extra": "mean: 68.85044366666904 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.9515325475617677,
            "unit": "iter/sec",
            "range": "stddev: 0.0018430137807367258",
            "extra": "mean: 338.80703800000117 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 438.95509154713636,
            "unit": "iter/sec",
            "range": "stddev: 0.000023682891365757035",
            "extra": "mean: 2.2781373749998224 msec\nrounds: 8"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 45.65399183514715,
            "unit": "iter/sec",
            "range": "stddev: 0.0004588836577000638",
            "extra": "mean: 21.903889666667453 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 49.54289904765318,
            "unit": "iter/sec",
            "range": "stddev: 0.00003683590572025439",
            "extra": "mean: 20.184527333334756 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 43.43686868131098,
            "unit": "iter/sec",
            "range": "stddev: 0.00002296493197131031",
            "extra": "mean: 23.021917333333402 msec\nrounds: 3"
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
          "id": "f31acf2facebc1052873829a6bca696ba84bd490",
          "message": "Merge remote-tracking branch 'origin/master'",
          "timestamp": "2026-12-07T16:02:29-03:00",
          "tree_id": "8fdf5ecbca5d875f5fc28e1791cac7dc6bbc83a5",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/f31acf2facebc1052873829a6bca696ba84bd490"
        },
        "date": 1796670202343,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 717.5776441336349,
            "unit": "iter/sec",
            "range": "stddev: 0.000026512868041178826",
            "extra": "mean: 1.393577417266597 msec\nrounds: 278"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 387.2193978337984,
            "unit": "iter/sec",
            "range": "stddev: 0.0000835027016576716",
            "extra": "mean: 2.582515249995865 msec\nrounds: 8"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1256.8892559245694,
            "unit": "iter/sec",
            "range": "stddev: 0.00016752018958087736",
            "extra": "mean: 795.6150434784317 usec\nrounds: 23"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 129.81429848248462,
            "unit": "iter/sec",
            "range": "stddev: 0.0001649649693362091",
            "extra": "mean: 7.703311666664566 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 66.8660150603164,
            "unit": "iter/sec",
            "range": "stddev: 0.0005479519389773561",
            "extra": "mean: 14.955280333334523 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 13.73501720798513,
            "unit": "iter/sec",
            "range": "stddev: 0.0002806614414791828",
            "extra": "mean: 72.80660699999923 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.7973793515266199,
            "unit": "iter/sec",
            "range": "stddev: 0.03283471999358533",
            "extra": "mean: 556.3655770000034 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 11.0096289995034,
            "unit": "iter/sec",
            "range": "stddev: 0.00020713272011016492",
            "extra": "mean: 90.82958200000253 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.2749989211955275,
            "unit": "iter/sec",
            "range": "stddev: 0.007084951725679092",
            "extra": "mean: 439.56064799999695 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 244.3091362724631,
            "unit": "iter/sec",
            "range": "stddev: 0.000011629589514066286",
            "extra": "mean: 4.093174799999133 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 29.746086218195625,
            "unit": "iter/sec",
            "range": "stddev: 0.000813259578583701",
            "extra": "mean: 33.617868000002694 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 33.15668409905374,
            "unit": "iter/sec",
            "range": "stddev: 0.00024002627284270634",
            "extra": "mean: 30.159831333331038 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 29.325093816106026,
            "unit": "iter/sec",
            "range": "stddev: 0.0001880660158677505",
            "extra": "mean: 34.10048766666781 msec\nrounds: 3"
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
          "id": "76ce5f5b3f2d6837a2e46780cd99d5333bf427f3",
          "message": "restore geometry_name as parameter in build_system. Show a DeprecationWarning if used.",
          "timestamp": "2026-12-08T14:41:16-03:00",
          "tree_id": "cb8fba4e91ccbd7c43403a1c6eef37375487e20c",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/76ce5f5b3f2d6837a2e46780cd99d5333bf427f3"
        },
        "date": 1796751719897,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 828.2640282635061,
            "unit": "iter/sec",
            "range": "stddev: 0.000021234916771192446",
            "extra": "mean: 1.2073444769737811 msec\nrounds: 304"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 519.1095651335885,
            "unit": "iter/sec",
            "range": "stddev: 0.00031027927187568684",
            "extra": "mean: 1.9263756000000853 msec\nrounds: 10"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1996.4859185837302,
            "unit": "iter/sec",
            "range": "stddev: 0.000022310808894655903",
            "extra": "mean: 500.8800666670272 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 187.2025001268014,
            "unit": "iter/sec",
            "range": "stddev: 0.00005902327206374339",
            "extra": "mean: 5.341809000000808 msec\nrounds: 4"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 95.17182845351762,
            "unit": "iter/sec",
            "range": "stddev: 0.00015152065000335763",
            "extra": "mean: 10.507311000002536 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 21.365953161344418,
            "unit": "iter/sec",
            "range": "stddev: 0.00012669165117211396",
            "extra": "mean: 46.80343499999869 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 2.571541801557186,
            "unit": "iter/sec",
            "range": "stddev: 0.04139536215790153",
            "extra": "mean: 388.87176533333206 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 14.61610735565883,
            "unit": "iter/sec",
            "range": "stddev: 0.0002259527800020457",
            "extra": "mean: 68.4176693333356 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.9590579475257037,
            "unit": "iter/sec",
            "range": "stddev: 0.000995584825881648",
            "extra": "mean: 337.94539266666845 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 418.62945009040095,
            "unit": "iter/sec",
            "range": "stddev: 0.00006648586197085767",
            "extra": "mean: 2.38874737499728 msec\nrounds: 8"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 45.69881810061093,
            "unit": "iter/sec",
            "range": "stddev: 0.0002084419126034095",
            "extra": "mean: 21.88240399999823 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 48.85627620263649,
            "unit": "iter/sec",
            "range": "stddev: 0.000775749109444653",
            "extra": "mean: 20.468199333334287 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 43.35676390663895,
            "unit": "iter/sec",
            "range": "stddev: 0.0000855693062979546",
            "extra": "mean: 23.064451999999847 msec\nrounds: 3"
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
          "id": "4114842fb418cd885f7d283d55ba73f736656978",
          "message": "cleanups and API",
          "timestamp": "2026-12-08T15:10:10-03:00",
          "tree_id": "167a7b9aa89b59b4a6ff2b3f145032b8372be5cd",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/4114842fb418cd885f7d283d55ba73f736656978"
        },
        "date": 1796753454032,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 717.3057397974632,
            "unit": "iter/sec",
            "range": "stddev: 0.000026043085520232485",
            "extra": "mean: 1.3941056714286961 msec\nrounds: 280"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 405.71380958000145,
            "unit": "iter/sec",
            "range": "stddev: 0.000030723572555647096",
            "extra": "mean: 2.464791625000906 msec\nrounds: 8"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1324.668313134993,
            "unit": "iter/sec",
            "range": "stddev: 0.0000377240562195403",
            "extra": "mean: 754.9059565208253 usec\nrounds: 23"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 130.61809090167415,
            "unit": "iter/sec",
            "range": "stddev: 0.00016059924073423063",
            "extra": "mean: 7.655907333332361 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 67.49098961543062,
            "unit": "iter/sec",
            "range": "stddev: 0.0002617623620941427",
            "extra": "mean: 14.816792666666837 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 13.815147787336095,
            "unit": "iter/sec",
            "range": "stddev: 0.0006315354788896793",
            "extra": "mean: 72.38431433333403 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.8587902304312662,
            "unit": "iter/sec",
            "range": "stddev: 0.032926480634298164",
            "extra": "mean: 537.9843210000009 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 11.066472567623473,
            "unit": "iter/sec",
            "range": "stddev: 0.0001443724375371948",
            "extra": "mean: 90.363030666668 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.3051021796281685,
            "unit": "iter/sec",
            "range": "stddev: 0.0020229009200584363",
            "extra": "mean: 433.8202483333333 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 245.6498723874191,
            "unit": "iter/sec",
            "range": "stddev: 0.00007590043281985027",
            "extra": "mean: 4.070834599998818 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 29.895973968977376,
            "unit": "iter/sec",
            "range": "stddev: 0.0005822833804226456",
            "extra": "mean: 33.44932000000019 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 33.4914356091604,
            "unit": "iter/sec",
            "range": "stddev: 0.00006976209271899096",
            "extra": "mean: 29.85837966666575 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 29.342726735676134,
            "unit": "iter/sec",
            "range": "stddev: 0.000396321825687276",
            "extra": "mean: 34.07999566666575 msec\nrounds: 3"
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
          "id": "6a7e193716b1f8c9c25a47985613594c3c6c9f53",
          "message": "storing symmetries",
          "timestamp": "2026-12-08T16:43:54-03:00",
          "tree_id": "0f7d072a89bc5fdb8732cbfcf08f5b3b837068fa",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/6a7e193716b1f8c9c25a47985613594c3c6c9f53"
        },
        "date": 1796759084475,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 1126.9804966655643,
            "unit": "iter/sec",
            "range": "stddev: 0.000022339069761176356",
            "extra": "mean: 887.3268019799227 usec\nrounds: 404"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 698.453397179704,
            "unit": "iter/sec",
            "range": "stddev: 0.00002117544562701485",
            "extra": "mean: 1.431734750003244 msec\nrounds: 12"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 2455.89780583627,
            "unit": "iter/sec",
            "range": "stddev: 0.00002909494409054773",
            "extra": "mean: 407.183066666524 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 236.40882139642667,
            "unit": "iter/sec",
            "range": "stddev: 0.00004064658271270287",
            "extra": "mean: 4.229960600002869 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 120.96266443014629,
            "unit": "iter/sec",
            "range": "stddev: 0.00022910337087248225",
            "extra": "mean: 8.267013666663084 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 26.870920535216655,
            "unit": "iter/sec",
            "range": "stddev: 0.00006641090549509054",
            "extra": "mean: 37.214951333335 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 3.392486012358925,
            "unit": "iter/sec",
            "range": "stddev: 0.022536151986583274",
            "extra": "mean: 294.76908566666776 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 17.43756068707097,
            "unit": "iter/sec",
            "range": "stddev: 0.00011485722687633479",
            "extra": "mean: 57.34747066666538 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 3.7430673806852672,
            "unit": "iter/sec",
            "range": "stddev: 0.0009983775296234475",
            "extra": "mean: 267.16056599999644 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 530.2729091955565,
            "unit": "iter/sec",
            "range": "stddev: 0.000011814675049907122",
            "extra": "mean: 1.885821399997667 msec\nrounds: 10"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 58.71614793886284,
            "unit": "iter/sec",
            "range": "stddev: 0.00003176349627944316",
            "extra": "mean: 17.03108999999851 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 63.57435898609083,
            "unit": "iter/sec",
            "range": "stddev: 0.00003143612623701064",
            "extra": "mean: 15.729612000001225 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 55.67921393421148,
            "unit": "iter/sec",
            "range": "stddev: 0.000007135578553918917",
            "extra": "mean: 17.96002366666964 msec\nrounds: 3"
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
          "id": "846d95e5ad53146aff99981de5eb3f53dc89d241",
          "message": "annotations",
          "timestamp": "2026-12-08T17:31:07-03:00",
          "tree_id": "5a53757b1f5a16a1180f8e4e603b96e1a7e8903a",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/846d95e5ad53146aff99981de5eb3f53dc89d241"
        },
        "date": 1796761904994,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 1286.5410719018748,
            "unit": "iter/sec",
            "range": "stddev: 0.000020024594976754845",
            "extra": "mean: 777.2779445911623 usec\nrounds: 379"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 794.397800789548,
            "unit": "iter/sec",
            "range": "stddev: 0.0000961744267319835",
            "extra": "mean: 1.2588151666660015 msec\nrounds: 12"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 3011.887316855471,
            "unit": "iter/sec",
            "range": "stddev: 0.000025767157546546727",
            "extra": "mean: 332.01773333407425 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 280.8620645394256,
            "unit": "iter/sec",
            "range": "stddev: 0.00008038604403751333",
            "extra": "mean: 3.5604666000011775 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 144.88415497621145,
            "unit": "iter/sec",
            "range": "stddev: 0.00009909051620026561",
            "extra": "mean: 6.902065999999725 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 29.821340349960163,
            "unit": "iter/sec",
            "range": "stddev: 0.00045963309720911075",
            "extra": "mean: 33.53303333333694 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 3.76598875475505,
            "unit": "iter/sec",
            "range": "stddev: 0.03233511643677014",
            "extra": "mean: 265.5345156666679 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 20.723924683038653,
            "unit": "iter/sec",
            "range": "stddev: 0.00023130906421530505",
            "extra": "mean: 48.25340833333769 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 4.598528983308106,
            "unit": "iter/sec",
            "range": "stddev: 0.00411823998382904",
            "extra": "mean: 217.46084533333013 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 651.8529817306168,
            "unit": "iter/sec",
            "range": "stddev: 0.00004403781068357776",
            "extra": "mean: 1.5340882499993806 msec\nrounds: 12"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 69.82061431760523,
            "unit": "iter/sec",
            "range": "stddev: 0.00008917246997054274",
            "extra": "mean: 14.322417666666828 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 74.4860684733456,
            "unit": "iter/sec",
            "range": "stddev: 0.00022797714605270257",
            "extra": "mean: 13.42532933333492 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 64.75900454528053,
            "unit": "iter/sec",
            "range": "stddev: 0.00004359905110046709",
            "extra": "mean: 15.441868000005835 msec\nrounds: 3"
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
          "id": "1e554ad0157341cdd99b76122314a5f33c1fbcb1",
          "message": "fix warning",
          "timestamp": "2026-12-08T17:33:01-03:00",
          "tree_id": "45140d6ec8a0fdc5c4cf9d9f9537a2edb4c6c622",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/1e554ad0157341cdd99b76122314a5f33c1fbcb1"
        },
        "date": 1796762040799,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 730.1412951179234,
            "unit": "iter/sec",
            "range": "stddev: 0.000029265361022443076",
            "extra": "mean: 1.3695979212331668 msec\nrounds: 292"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 409.4357749827745,
            "unit": "iter/sec",
            "range": "stddev: 0.00005463970635348285",
            "extra": "mean: 2.4423855000019756 msec\nrounds: 8"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1343.4543090653422,
            "unit": "iter/sec",
            "range": "stddev: 0.00003106818796172078",
            "extra": "mean: 744.3498399999271 usec\nrounds: 25"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 133.07672591857926,
            "unit": "iter/sec",
            "range": "stddev: 0.0000691654532118845",
            "extra": "mean: 7.514462000003164 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 68.50787049245264,
            "unit": "iter/sec",
            "range": "stddev: 0.0005199666792529874",
            "extra": "mean: 14.596862999998924 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 13.704452401624563,
            "unit": "iter/sec",
            "range": "stddev: 0.002072605979366543",
            "extra": "mean: 72.96898633333626 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.8823513313600901,
            "unit": "iter/sec",
            "range": "stddev: 0.033175725308829423",
            "extra": "mean: 531.2504543333318 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 11.074031889121915,
            "unit": "iter/sec",
            "range": "stddev: 0.0010786060098395272",
            "extra": "mean: 90.30134733333266 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.336349283270837,
            "unit": "iter/sec",
            "range": "stddev: 0.0005134695189494593",
            "extra": "mean: 428.0181936666689 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 245.09543207324208,
            "unit": "iter/sec",
            "range": "stddev: 0.0000880365741294692",
            "extra": "mean: 4.080043399997635 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 30.240839863119604,
            "unit": "iter/sec",
            "range": "stddev: 0.0013248353646550658",
            "extra": "mean: 33.06786466666741 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 34.14677437788274,
            "unit": "iter/sec",
            "range": "stddev: 0.00020076312169521387",
            "extra": "mean: 29.2853430000027 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 29.28181745447541,
            "unit": "iter/sec",
            "range": "stddev: 0.0018367716829404699",
            "extra": "mean: 34.15088566666687 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "b609f5dff9afc587cd1303a3b927f9d7417b39f5",
          "message": "Merge pull request #196 from QILPCM-IFLP-CONICET/rename_parms\n\nnormalize parameter names",
          "timestamp": "2026-12-08T21:42:50-03:00",
          "tree_id": "dc101c03fc810f8df3e1fa99e1bd48460e023acc",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/b609f5dff9afc587cd1303a3b927f9d7417b39f5"
        },
        "date": 1796777011793,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 669.5338094163659,
            "unit": "iter/sec",
            "range": "stddev: 0.000048224338167046555",
            "extra": "mean: 1.493576554217183 msec\nrounds: 249"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 372.65944580409575,
            "unit": "iter/sec",
            "range": "stddev: 0.0002871929663980032",
            "extra": "mean: 2.6834151428585886 msec\nrounds: 7"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1152.3482315028082,
            "unit": "iter/sec",
            "range": "stddev: 0.00013918602758363705",
            "extra": "mean: 867.7932352930096 usec\nrounds: 17"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 147.41653263640578,
            "unit": "iter/sec",
            "range": "stddev: 0.00010078244590699235",
            "extra": "mean: 6.783499666665212 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 73.51207516697052,
            "unit": "iter/sec",
            "range": "stddev: 0.0006334281149054208",
            "extra": "mean: 13.603207333334902 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 16.833753264401224,
            "unit": "iter/sec",
            "range": "stddev: 0.0001511201017213567",
            "extra": "mean: 59.4044586666674 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 2.1424875193799533,
            "unit": "iter/sec",
            "range": "stddev: 0.0341355774400375",
            "extra": "mean: 466.7471763333329 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 11.578582529317131,
            "unit": "iter/sec",
            "range": "stddev: 0.00019629096954198913",
            "extra": "mean: 86.36635766666483 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.3944827745442794,
            "unit": "iter/sec",
            "range": "stddev: 0.001628416164297613",
            "extra": "mean: 417.6267253333326 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 335.2485765226178,
            "unit": "iter/sec",
            "range": "stddev: 0.00006684023484569625",
            "extra": "mean: 2.9828612857138688 msec\nrounds: 7"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 36.76609677623854,
            "unit": "iter/sec",
            "range": "stddev: 0.00035828622892096983",
            "extra": "mean: 27.19897099999713 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 40.128587510774175,
            "unit": "iter/sec",
            "range": "stddev: 0.00009259610195723884",
            "extra": "mean: 24.91989033333179 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 34.33109135666899,
            "unit": "iter/sec",
            "range": "stddev: 0.0005043178781761571",
            "extra": "mean: 29.12811566666799 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "230bbe31326deb7b7ef62ffbf9deb388f6500f6a",
          "message": "Merge pull request #197 from QILPCM-IFLP-CONICET/more_api_fixes\n\nfix spin loop modeo. Simplify the entry point to variational meanfield",
          "timestamp": "2026-12-09T00:55:49-03:00",
          "tree_id": "68316506cefb03d36d1a36ecd8937cb1fc14c40e",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/230bbe31326deb7b7ef62ffbf9deb388f6500f6a"
        },
        "date": 1796788592029,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 881.6269426048704,
            "unit": "iter/sec",
            "range": "stddev: 0.00004114998472098003",
            "extra": "mean: 1.134266606060589 msec\nrounds: 297"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 530.273146643719,
            "unit": "iter/sec",
            "range": "stddev: 0.00004618673818262709",
            "extra": "mean: 1.885820555555837 msec\nrounds: 9"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1718.2748544146048,
            "unit": "iter/sec",
            "range": "stddev: 0.00013696351937832353",
            "extra": "mean: 581.9790689660576 usec\nrounds: 29"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 176.29228414509083,
            "unit": "iter/sec",
            "range": "stddev: 0.0001028852353389978",
            "extra": "mean: 5.672397999999745 msec\nrounds: 4"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 89.86187869797863,
            "unit": "iter/sec",
            "range": "stddev: 0.0004550881495327328",
            "extra": "mean: 11.12818933333178 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 19.630178045910995,
            "unit": "iter/sec",
            "range": "stddev: 0.0007679212818780092",
            "extra": "mean: 50.94197300000047 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 2.466111704068504,
            "unit": "iter/sec",
            "range": "stddev: 0.03218686763979567",
            "extra": "mean: 405.4966359999976 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 12.922221527676598,
            "unit": "iter/sec",
            "range": "stddev: 0.0006610414681866126",
            "extra": "mean: 77.38607466666754 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.8435732740240764,
            "unit": "iter/sec",
            "range": "stddev: 0.0006430127440938239",
            "extra": "mean: 351.6702063333336 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 394.33042974682894,
            "unit": "iter/sec",
            "range": "stddev: 0.00006987683842125581",
            "extra": "mean: 2.535944285714972 msec\nrounds: 7"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 42.64660206588369,
            "unit": "iter/sec",
            "range": "stddev: 0.00030841778789572963",
            "extra": "mean: 23.44852699999696 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 46.169074845610524,
            "unit": "iter/sec",
            "range": "stddev: 0.00015074524591581962",
            "extra": "mean: 21.659520000000043 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 40.83274462723468,
            "unit": "iter/sec",
            "range": "stddev: 0.00007623220613012986",
            "extra": "mean: 24.490149000001793 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "7fefbb68a0bdea10588d4213b593e9e5a4f101dc",
          "message": "Merge pull request #198 from QILPCM-IFLP-CONICET/su2_sr\n\nsu2 symmetry",
          "timestamp": "2026-12-09T08:27:49-03:00",
          "tree_id": "6950e3b1d37e134b0c278ddca139c0cf1c4fad0b",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/7fefbb68a0bdea10588d4213b593e9e5a4f101dc"
        },
        "date": 1796815718312,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 723.8868716621163,
            "unit": "iter/sec",
            "range": "stddev: 0.000026337314624500066",
            "extra": "mean: 1.3814313246265961 msec\nrounds: 268"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 391.3929120204209,
            "unit": "iter/sec",
            "range": "stddev: 0.0000687531921749475",
            "extra": "mean: 2.554977285709827 msec\nrounds: 7"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1267.2894718522364,
            "unit": "iter/sec",
            "range": "stddev: 0.00004627248314263313",
            "extra": "mean: 789.085700000669 usec\nrounds: 20"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 125.24490074783111,
            "unit": "iter/sec",
            "range": "stddev: 0.00006089415610248145",
            "extra": "mean: 7.984356999997999 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 65.60306028653548,
            "unit": "iter/sec",
            "range": "stddev: 0.0004897049599419379",
            "extra": "mean: 15.24319133333544 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 12.920895311404486,
            "unit": "iter/sec",
            "range": "stddev: 0.0001761237571440782",
            "extra": "mean: 77.3940176666675 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.7263045553620524,
            "unit": "iter/sec",
            "range": "stddev: 0.04670780923350467",
            "extra": "mean: 579.272062333331 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 10.629580184234667,
            "unit": "iter/sec",
            "range": "stddev: 0.0005169176658126848",
            "extra": "mean: 94.07709266666586 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.2191901410885984,
            "unit": "iter/sec",
            "range": "stddev: 0.0015156535796647594",
            "extra": "mean: 450.6148353333354 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 242.30585618853624,
            "unit": "iter/sec",
            "range": "stddev: 0.00003299696274803189",
            "extra": "mean: 4.127015399998868 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 29.137268498208797,
            "unit": "iter/sec",
            "range": "stddev: 0.0003486867369182186",
            "extra": "mean: 34.32030700000155 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 32.005220520877025,
            "unit": "iter/sec",
            "range": "stddev: 0.0005837881433972445",
            "extra": "mean: 31.2449026666665 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 26.072853828461756,
            "unit": "iter/sec",
            "range": "stddev: 0.0034553538191609123",
            "extra": "mean: 38.3540676666693 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "188f898a584e39567cab13001bca03249dacb06c",
          "message": "Merge pull request #199 from QILPCM-IFLP-CONICET/su2_sr\n\nmissing tests",
          "timestamp": "2026-12-09T11:19:02-03:00",
          "tree_id": "a4d06d2598eb1927b78e992addc5fc178b646c16",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/188f898a584e39567cab13001bca03249dacb06c"
        },
        "date": 1796825976993,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 1248.0495497847553,
            "unit": "iter/sec",
            "range": "stddev: 0.00002079722112715902",
            "extra": "mean: 801.2502389608368 usec\nrounds: 385"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 782.666749108147,
            "unit": "iter/sec",
            "range": "stddev: 0.00007412235708840041",
            "extra": "mean: 1.2776829999990487 msec\nrounds: 12"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 2892.7668678735367,
            "unit": "iter/sec",
            "range": "stddev: 0.00003376006706243915",
            "extra": "mean: 345.6897999993676 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 257.8837379648887,
            "unit": "iter/sec",
            "range": "stddev: 0.00010788511319425464",
            "extra": "mean: 3.8777164000009634 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 132.26691516386552,
            "unit": "iter/sec",
            "range": "stddev: 0.0002787053430819674",
            "extra": "mean: 7.560469666666829 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 28.978476256077844,
            "unit": "iter/sec",
            "range": "stddev: 0.0001446539548571821",
            "extra": "mean: 34.508370666668974 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 3.2881140130122555,
            "unit": "iter/sec",
            "range": "stddev: 0.045824582459675814",
            "extra": "mean: 304.1257073333341 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 20.227786724526815,
            "unit": "iter/sec",
            "range": "stddev: 0.0005379036908894802",
            "extra": "mean: 49.436946000002514 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 4.155717683862449,
            "unit": "iter/sec",
            "range": "stddev: 0.02542218331459544",
            "extra": "mean: 240.63232299999981 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 628.5661635813432,
            "unit": "iter/sec",
            "range": "stddev: 0.0001440459416998506",
            "extra": "mean: 1.5909224166671028 msec\nrounds: 12"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 61.596059856095025,
            "unit": "iter/sec",
            "range": "stddev: 0.00030862062266569235",
            "extra": "mean: 16.23480466666649 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 67.65362175545859,
            "unit": "iter/sec",
            "range": "stddev: 0.00005380702129133202",
            "extra": "mean: 14.781174666666175 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 57.86356939181316,
            "unit": "iter/sec",
            "range": "stddev: 0.0006184799508614051",
            "extra": "mean: 17.282031000000586 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "0b5cf96a300bca36ac239a660213cecd498603cf",
          "message": "Merge pull request #200 from QILPCM-IFLP-CONICET/less_expensive_local_variance\n\nless expensive local variance",
          "timestamp": "2026-12-12T19:18:01-03:00",
          "tree_id": "b93ce02080dfc7aaedbf6be58791df41166d783a",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/0b5cf96a300bca36ac239a660213cecd498603cf"
        },
        "date": 1797113924875,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 734.3984941065706,
            "unit": "iter/sec",
            "range": "stddev: 0.0000210090208909481",
            "extra": "mean: 1.3616585655129176 msec\nrounds: 290"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 406.849411558525,
            "unit": "iter/sec",
            "range": "stddev: 0.000035121283559617774",
            "extra": "mean: 2.45791187498412 msec\nrounds: 8"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1286.023183870286,
            "unit": "iter/sec",
            "range": "stddev: 0.00011730550096728318",
            "extra": "mean: 777.5909583453237 usec\nrounds: 24"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 132.64689449731125,
            "unit": "iter/sec",
            "range": "stddev: 0.000051901216015355624",
            "extra": "mean: 7.538812000007056 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 68.12214163745924,
            "unit": "iter/sec",
            "range": "stddev: 0.0005811042994287901",
            "extra": "mean: 14.679515000011634 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 13.935535642829969,
            "unit": "iter/sec",
            "range": "stddev: 0.00016302288088088242",
            "extra": "mean: 71.7589926666733 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.7982865706166034,
            "unit": "iter/sec",
            "range": "stddev: 0.021671196812493437",
            "extra": "mean: 556.0848956666101 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 10.816825355501289,
            "unit": "iter/sec",
            "range": "stddev: 0.0001382540831141657",
            "extra": "mean: 92.44856666668966 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.309751454667431,
            "unit": "iter/sec",
            "range": "stddev: 0.005965222474263633",
            "extra": "mean: 432.9470160000331 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 249.13101855283585,
            "unit": "iter/sec",
            "range": "stddev: 0.00004563304281330105",
            "extra": "mean: 4.0139521999662975 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 31.017689460681854,
            "unit": "iter/sec",
            "range": "stddev: 0.0001065658290907371",
            "extra": "mean: 32.239667666658534 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 34.39525905843123,
            "unit": "iter/sec",
            "range": "stddev: 0.0002055909595480649",
            "extra": "mean: 29.07377433329354 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 30.21727428905183,
            "unit": "iter/sec",
            "range": "stddev: 0.00044633665960310144",
            "extra": "mean: 33.09365333332911 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "3d812f207f0f26a3fb5c70afa70cce7a50353917",
          "message": "Merge pull request #201 from QILPCM-IFLP-CONICET/less_expensive_local_variance\n\nfaster compute_t_score using _local_variance",
          "timestamp": "2026-12-13T00:59:40-03:00",
          "tree_id": "11c67d15b5a592594a9a975e00175ca7c4375eda",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/3d812f207f0f26a3fb5c70afa70cce7a50353917"
        },
        "date": 1797134416170,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 937.0657855868292,
            "unit": "iter/sec",
            "range": "stddev: 0.00003435066048417196",
            "extra": "mean: 1.0671609351031408 msec\nrounds: 339"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 637.645857867206,
            "unit": "iter/sec",
            "range": "stddev: 0.0000357734232072543",
            "extra": "mean: 1.5682686363631277 msec\nrounds: 11"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 2200.753464625411,
            "unit": "iter/sec",
            "range": "stddev: 0.00003559500960015061",
            "extra": "mean: 454.38983333383476 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 210.26391748709955,
            "unit": "iter/sec",
            "range": "stddev: 0.00008667691666155086",
            "extra": "mean: 4.755927749997113 msec\nrounds: 4"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 92.0440102912566,
            "unit": "iter/sec",
            "range": "stddev: 0.002834561952402058",
            "extra": "mean: 10.864368000000013 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 23.61398223244365,
            "unit": "iter/sec",
            "range": "stddev: 0.00036405393866239215",
            "extra": "mean: 42.34779166667124 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 2.9573823809496633,
            "unit": "iter/sec",
            "range": "stddev: 0.024839316335630444",
            "extra": "mean: 338.13686266666804 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 14.336905366934186,
            "unit": "iter/sec",
            "range": "stddev: 0.0002905768194780171",
            "extra": "mean: 69.75005933333023 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.9634747382206066,
            "unit": "iter/sec",
            "range": "stddev: 0.0003082450064071962",
            "extra": "mean: 337.4417156666709 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 459.166284889642,
            "unit": "iter/sec",
            "range": "stddev: 0.000021994126515953763",
            "extra": "mean: 2.17786024999711 msec\nrounds: 8"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 52.32578887318473,
            "unit": "iter/sec",
            "range": "stddev: 0.0001412196410595257",
            "extra": "mean: 19.11103533333384 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 56.34347629220843,
            "unit": "iter/sec",
            "range": "stddev: 0.00046503128521777884",
            "extra": "mean: 17.7482836666627 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 49.10213071329361,
            "unit": "iter/sec",
            "range": "stddev: 0.00011050720612353376",
            "extra": "mean: 20.36571500000643 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "99db47a5e5f1aca771705f144bec4dfae8ae5648",
          "message": "Merge pull request #202 from QILPCM-IFLP-CONICET/sparse_reference_generators\n\nhandle reference generators by sparse diagonalization",
          "timestamp": "2026-12-13T07:41:12-03:00",
          "tree_id": "69448da192e12818910fd2e043fd38c242ea63f8",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/99db47a5e5f1aca771705f144bec4dfae8ae5648"
        },
        "date": 1797158508459,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 851.2376147723567,
            "unit": "iter/sec",
            "range": "stddev: 0.000016837203606461316",
            "extra": "mean: 1.1747601170883717 msec\nrounds: 316"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 552.284741223673,
            "unit": "iter/sec",
            "range": "stddev: 0.0002397876409576555",
            "extra": "mean: 1.810660199998182 msec\nrounds: 10"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1829.061073447268,
            "unit": "iter/sec",
            "range": "stddev: 0.00020332082341962822",
            "extra": "mean: 546.7285999998239 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 188.21704813567797,
            "unit": "iter/sec",
            "range": "stddev: 0.00014367105193670117",
            "extra": "mean: 5.313014999996923 msec\nrounds: 4"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 96.8577786869425,
            "unit": "iter/sec",
            "range": "stddev: 0.00021941867198839167",
            "extra": "mean: 10.324416000000744 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 21.702057658895036,
            "unit": "iter/sec",
            "range": "stddev: 0.00042286900075097684",
            "extra": "mean: 46.07857999999965 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 2.732898211907954,
            "unit": "iter/sec",
            "range": "stddev: 0.031008613543214988",
            "extra": "mean: 365.9119083333356 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 14.681914487391582,
            "unit": "iter/sec",
            "range": "stddev: 0.00017057043315163377",
            "extra": "mean: 68.11100833333228 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 3.003837275958884,
            "unit": "iter/sec",
            "range": "stddev: 0.0009375085961527894",
            "extra": "mean: 332.9075139999986 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 431.6789310249186,
            "unit": "iter/sec",
            "range": "stddev: 0.00004779205027899753",
            "extra": "mean: 2.316536499999522 msec\nrounds: 8"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 47.55287741272581,
            "unit": "iter/sec",
            "range": "stddev: 0.00028618317992319366",
            "extra": "mean: 21.029221666665876 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 51.708294687850305,
            "unit": "iter/sec",
            "range": "stddev: 0.0000807051423485941",
            "extra": "mean: 19.33925699999861 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 44.90129012632051,
            "unit": "iter/sec",
            "range": "stddev: 0.00004516636199599733",
            "extra": "mean: 22.27107499999903 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "fa244b739d40859c5e07d9c65ad43d60adb9ab76",
          "message": "Merge pull request #203 from QILPCM-IFLP-CONICET/sparse_reference_generators\n\nimprove handling degenerate spectrum in generation building",
          "timestamp": "2026-12-13T08:35:49-03:00",
          "tree_id": "4f24287f037dbfcb5d20ee0fe90465f3dd32acf6",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/fa244b739d40859c5e07d9c65ad43d60adb9ab76"
        },
        "date": 1797161790035,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 735.0110404401086,
            "unit": "iter/sec",
            "range": "stddev: 0.000016410338491910943",
            "extra": "mean: 1.3605237812499005 msec\nrounds: 256"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 394.7094915938714,
            "unit": "iter/sec",
            "range": "stddev: 0.00026353226219829115",
            "extra": "mean: 2.5335088750004786 msec\nrounds: 8"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1359.1928656074776,
            "unit": "iter/sec",
            "range": "stddev: 0.00003316012015555975",
            "extra": "mean: 735.730760000024 usec\nrounds: 25"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 134.0443821843555,
            "unit": "iter/sec",
            "range": "stddev: 0.00012185194904596533",
            "extra": "mean: 7.460215666663809 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 69.63030578287976,
            "unit": "iter/sec",
            "range": "stddev: 0.0003493211786807952",
            "extra": "mean: 14.361562666666808 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 14.22725314755477,
            "unit": "iter/sec",
            "range": "stddev: 0.00026335025776354557",
            "extra": "mean: 70.2876366666653 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.9092076821339266,
            "unit": "iter/sec",
            "range": "stddev: 0.029663745933488268",
            "extra": "mean: 523.7774860000026 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 11.18588752634814,
            "unit": "iter/sec",
            "range": "stddev: 0.0008733426316084893",
            "extra": "mean: 89.39836000000174 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.3492386234691587,
            "unit": "iter/sec",
            "range": "stddev: 0.0006263488323318043",
            "extra": "mean: 425.6698276666692 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 248.29715329311986,
            "unit": "iter/sec",
            "range": "stddev: 0.00008337977642223971",
            "extra": "mean: 4.027432399998077 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 31.64636578673506,
            "unit": "iter/sec",
            "range": "stddev: 0.0002521204880378941",
            "extra": "mean: 31.59920499999913 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 35.11324436815395,
            "unit": "iter/sec",
            "range": "stddev: 0.00007988189052410359",
            "extra": "mean: 28.479282333333817 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 31.006224540919327,
            "unit": "iter/sec",
            "range": "stddev: 0.0000425892653724665",
            "extra": "mean: 32.25158866666552 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "c00f483006f2fcb95963ac7452059d4021a722cb",
          "message": "Merge pull request #204 from QILPCM-IFLP-CONICET/sparse_reference_generators\n\nimprove handling for sparse quadratic forms",
          "timestamp": "2026-12-13T13:53:23-03:00",
          "tree_id": "3d00736b9ba0e55228aff1d06b6382d0f2c00081",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/c00f483006f2fcb95963ac7452059d4021a722cb"
        },
        "date": 1797180846713,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 725.5959400721051,
            "unit": "iter/sec",
            "range": "stddev: 0.000025569989531834844",
            "extra": "mean: 1.3781775017933897 msec\nrounds: 279"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 396.35146585275237,
            "unit": "iter/sec",
            "range": "stddev: 0.00024682240116481556",
            "extra": "mean: 2.5230132499913793 msec\nrounds: 8"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1343.8181007793555,
            "unit": "iter/sec",
            "range": "stddev: 0.00002954777112432201",
            "extra": "mean: 744.1483333347302 usec\nrounds: 24"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 130.81495931844537,
            "unit": "iter/sec",
            "range": "stddev: 0.00019477813162399442",
            "extra": "mean: 7.644385666670435 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 65.79537073856055,
            "unit": "iter/sec",
            "range": "stddev: 0.000037817025467567766",
            "extra": "mean: 15.198637666676026 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 13.969975217032834,
            "unit": "iter/sec",
            "range": "stddev: 0.001002825910872168",
            "extra": "mean: 71.58208833332462 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.890418460913215,
            "unit": "iter/sec",
            "range": "stddev: 0.03361398966314815",
            "extra": "mean: 528.9834080000068 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 11.137539833132255,
            "unit": "iter/sec",
            "range": "stddev: 0.00020116241282185362",
            "extra": "mean: 89.78643533333752 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.328673460319456,
            "unit": "iter/sec",
            "range": "stddev: 0.0013076160411533211",
            "extra": "mean: 429.42903633333646 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 247.9516835394367,
            "unit": "iter/sec",
            "range": "stddev: 0.000015018227368914614",
            "extra": "mean: 4.033043800006908 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 30.32381835256903,
            "unit": "iter/sec",
            "range": "stddev: 0.00083206932878872",
            "extra": "mean: 32.97737733332914 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 34.49157577752227,
            "unit": "iter/sec",
            "range": "stddev: 0.00011106490943842488",
            "extra": "mean: 28.992586666674924 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 30.549186389625554,
            "unit": "iter/sec",
            "range": "stddev: 0.00016201521354182216",
            "extra": "mean: 32.7340960000034 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "64a919c0709889fda5ed953c4b1406e656e85e96",
          "message": "Merge pull request #205 from QILPCM-IFLP-CONICET/sparse_reference_generators\n\nfaster path for expect for block operators over product states",
          "timestamp": "2026-12-13T14:07:47-03:00",
          "tree_id": "10379dfbe56f0883ae36c59d029d59694005c27a",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/64a919c0709889fda5ed953c4b1406e656e85e96"
        },
        "date": 1797181704232,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 1028.5986341609396,
            "unit": "iter/sec",
            "range": "stddev: 0.00006550435020336136",
            "extra": "mean: 972.1965077425284 usec\nrounds: 323"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 595.3567058916168,
            "unit": "iter/sec",
            "range": "stddev: 0.00025602350837509855",
            "extra": "mean: 1.6796652999857997 msec\nrounds: 10"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 2096.810583366725,
            "unit": "iter/sec",
            "range": "stddev: 0.00004288972963083072",
            "extra": "mean: 476.914799997985 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 209.88658148916267,
            "unit": "iter/sec",
            "range": "stddev: 0.0001259816948908518",
            "extra": "mean: 4.764477999998462 msec\nrounds: 4"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 96.9136773400878,
            "unit": "iter/sec",
            "range": "stddev: 0.0006670610898830695",
            "extra": "mean: 10.318460999997114 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 22.122238389714617,
            "unit": "iter/sec",
            "range": "stddev: 0.0006508246409693216",
            "extra": "mean: 45.20338233335982 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 2.894527018857162,
            "unit": "iter/sec",
            "range": "stddev: 0.023474722162134014",
            "extra": "mean: 345.47958733334855 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 15.265194981449207,
            "unit": "iter/sec",
            "range": "stddev: 0.0010709458854930435",
            "extra": "mean: 65.5084983333154 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 3.376675712465775,
            "unit": "iter/sec",
            "range": "stddev: 0.003090250312325267",
            "extra": "mean: 296.14925599999725 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 439.8206587265788,
            "unit": "iter/sec",
            "range": "stddev: 0.00016985533930978159",
            "extra": "mean: 2.2736540000083654 msec\nrounds: 9"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 56.34827138531052,
            "unit": "iter/sec",
            "range": "stddev: 0.0003995761117270907",
            "extra": "mean: 17.746773333328747 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 48.05179522224987,
            "unit": "iter/sec",
            "range": "stddev: 0.0006966677395106287",
            "extra": "mean: 20.810877000011867 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 45.38318383608888,
            "unit": "iter/sec",
            "range": "stddev: 0.00011621950906675515",
            "extra": "mean: 22.034593333330577 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "0d8e04f9f155cbd5af28043d562dba056267046c",
          "message": "Merge pull request #206 from QILPCM-IFLP-CONICET/sparse_reference_generators\n\nCHANGES.rst",
          "timestamp": "2026-12-13T19:19:17-03:00",
          "tree_id": "caa65646297ab7170f671d03c7c187411050c827",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/0d8e04f9f155cbd5af28043d562dba056267046c"
        },
        "date": 1797200399866,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 728.7712449139761,
            "unit": "iter/sec",
            "range": "stddev: 0.000032353987643951154",
            "extra": "mean: 1.3721726906473095 msec\nrounds: 278"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 384.6741953820374,
            "unit": "iter/sec",
            "range": "stddev: 0.00029859334107429017",
            "extra": "mean: 2.5996024999983547 msec\nrounds: 8"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1255.5356041647988,
            "unit": "iter/sec",
            "range": "stddev: 0.00020798291627508342",
            "extra": "mean: 796.4728333333208 usec\nrounds: 24"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 132.04112024563725,
            "unit": "iter/sec",
            "range": "stddev: 0.0000202883569917084",
            "extra": "mean: 7.573398333335035 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 64.79188888486098,
            "unit": "iter/sec",
            "range": "stddev: 0.00034661832530808254",
            "extra": "mean: 15.434030666663526 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 13.706059321817637,
            "unit": "iter/sec",
            "range": "stddev: 0.00006254827942971796",
            "extra": "mean: 72.9604313333283 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.908447728027993,
            "unit": "iter/sec",
            "range": "stddev: 0.03279890420010472",
            "extra": "mean: 523.9860570000019 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 11.006863718781249,
            "unit": "iter/sec",
            "range": "stddev: 0.00026723862490231814",
            "extra": "mean: 90.85240133333154 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.233349001864741,
            "unit": "iter/sec",
            "range": "stddev: 0.02896863479735616",
            "extra": "mean: 447.75805266666663 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 243.02347645639819,
            "unit": "iter/sec",
            "range": "stddev: 0.00002365686132438173",
            "extra": "mean: 4.114828800004489 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 35.80316664926526,
            "unit": "iter/sec",
            "range": "stddev: 0.00036270643129046853",
            "extra": "mean: 27.930490333332614 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 34.12164920712933,
            "unit": "iter/sec",
            "range": "stddev: 0.00005550044808832462",
            "extra": "mean: 29.306907000001086 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 28.96396449322947,
            "unit": "iter/sec",
            "range": "stddev: 0.000986420480931058",
            "extra": "mean: 34.52566033333445 msec\nrounds: 3"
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
          "id": "dfa07fb162c5773c084757c97f50c3b0e64c2d81",
          "message": "synthetize CHANGES.rst",
          "timestamp": "2026-12-13T19:52:00-03:00",
          "tree_id": "4ce272e0abf5a0177095678a3854f4958d8e54a1",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/dfa07fb162c5773c084757c97f50c3b0e64c2d81"
        },
        "date": 1797202353619,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 1350.808129145476,
            "unit": "iter/sec",
            "range": "stddev: 0.000055404985966449165",
            "extra": "mean: 740.2975881057231 usec\nrounds: 454"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 845.4530027772756,
            "unit": "iter/sec",
            "range": "stddev: 0.0001666560942146554",
            "extra": "mean: 1.1827978571429096 msec\nrounds: 14"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 3175.337030261125,
            "unit": "iter/sec",
            "range": "stddev: 0.00001949677032055187",
            "extra": "mean: 314.92720000111757 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 297.22899353906996,
            "unit": "iter/sec",
            "range": "stddev: 0.0000575526862373504",
            "extra": "mean: 3.3644093333329295 msec\nrounds: 6"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 144.2123682873332,
            "unit": "iter/sec",
            "range": "stddev: 0.00012961032743866345",
            "extra": "mean: 6.934217999995458 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 32.78088258264815,
            "unit": "iter/sec",
            "range": "stddev: 0.0004263354483440746",
            "extra": "mean: 30.505585000000224 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 4.085780097864686,
            "unit": "iter/sec",
            "range": "stddev: 0.03301385471206849",
            "extra": "mean: 244.7513023333343 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 22.441793729485862,
            "unit": "iter/sec",
            "range": "stddev: 0.00021237485225034507",
            "extra": "mean: 44.559717999997396 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 4.771613389466562,
            "unit": "iter/sec",
            "range": "stddev: 0.0021305225316397424",
            "extra": "mean: 209.57272066666613 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 676.5179827584186,
            "unit": "iter/sec",
            "range": "stddev: 0.00002838844326959793",
            "extra": "mean: 1.4781573076928767 msec\nrounds: 13"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 82.99769526469144,
            "unit": "iter/sec",
            "range": "stddev: 0.000045660108544213236",
            "extra": "mean: 12.048527333329654 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 76.55618240040998,
            "unit": "iter/sec",
            "range": "stddev: 0.00021232575779446316",
            "extra": "mean: 13.062302333333756 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 65.86543559775838,
            "unit": "iter/sec",
            "range": "stddev: 0.00004602101463431657",
            "extra": "mean: 15.182470000001539 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "bf8ccf0d9f1151b3311f4dbcb4ad570e4634d588",
          "message": "Merge pull request #207 from QILPCM-IFLP-CONICET/long_range_geometry\n\nFixes in geometry",
          "timestamp": "2026-12-13T21:53:15-03:00",
          "tree_id": "b31a4b3275a131128b5bf73258ee4c43a5efc941",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/bf8ccf0d9f1151b3311f4dbcb4ad570e4634d588"
        },
        "date": 1797209641223,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 556.5437298671169,
            "unit": "iter/sec",
            "range": "stddev: 0.0003354373201584072",
            "extra": "mean: 1.7968039999997212 msec\nrounds: 271"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 452.35277726553704,
            "unit": "iter/sec",
            "range": "stddev: 0.0000578431472046165",
            "extra": "mean: 2.2106639999979194 msec\nrounds: 8"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1507.1113046937426,
            "unit": "iter/sec",
            "range": "stddev: 0.000041409881437716174",
            "extra": "mean: 663.5209999988742 usec\nrounds: 28"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 150.27808960484202,
            "unit": "iter/sec",
            "range": "stddev: 0.0001822425036354215",
            "extra": "mean: 6.654329999998747 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 69.61367335064752,
            "unit": "iter/sec",
            "range": "stddev: 0.00030695969850348063",
            "extra": "mean: 14.364993999999834 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 16.434745563348432,
            "unit": "iter/sec",
            "range": "stddev: 0.0004335983855246738",
            "extra": "mean: 60.84669800000597 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 2.115261436117946,
            "unit": "iter/sec",
            "range": "stddev: 0.032407802772541884",
            "extra": "mean: 472.75480133333286 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 10.01616304892441,
            "unit": "iter/sec",
            "range": "stddev: 0.0007249716505289024",
            "extra": "mean: 99.83863033333762 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.1495235292703105,
            "unit": "iter/sec",
            "range": "stddev: 0.007196584173579352",
            "extra": "mean: 465.21937833333027 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 253.24253001618737,
            "unit": "iter/sec",
            "range": "stddev: 0.000020378727714833594",
            "extra": "mean: 3.948783800004208 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 41.36138118446157,
            "unit": "iter/sec",
            "range": "stddev: 0.0008371680265480459",
            "extra": "mean: 24.17714233333375 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 39.32478659782834,
            "unit": "iter/sec",
            "range": "stddev: 0.0001718488411374704",
            "extra": "mean: 25.42925433332736 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 33.94238992100967,
            "unit": "iter/sec",
            "range": "stddev: 0.0003084831558792373",
            "extra": "mean: 29.461685000001125 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "a4eea9f543f2606fefa754d9663c23e41ae37795",
          "message": "Merge pull request #209 from QILPCM-IFLP-CONICET/fast_path_quadraticform_expect\n\nfast path for  quadratic operators expectation values against produt operators",
          "timestamp": "2026-12-13T23:51:22-03:00",
          "tree_id": "750ddf56e6ebb779db66d649c4d0d14995ee04ec",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/a4eea9f543f2606fefa754d9663c23e41ae37795"
        },
        "date": 1797216733842,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 1100.207606993872,
            "unit": "iter/sec",
            "range": "stddev: 0.000025070213391371565",
            "extra": "mean: 908.9193654389719 usec\nrounds: 353"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 684.949764357938,
            "unit": "iter/sec",
            "range": "stddev: 0.00003802443481742489",
            "extra": "mean: 1.4599610833319805 msec\nrounds: 12"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 2418.465857483329,
            "unit": "iter/sec",
            "range": "stddev: 0.00003708246917371441",
            "extra": "mean: 413.4852666643004 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 234.79770557545294,
            "unit": "iter/sec",
            "range": "stddev: 0.000049427126550314634",
            "extra": "mean: 4.258985400002757 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 116.55281075846443,
            "unit": "iter/sec",
            "range": "stddev: 0.0000896761074273309",
            "extra": "mean: 8.579801666665313 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 26.0668725630979,
            "unit": "iter/sec",
            "range": "stddev: 0.0003883369135778668",
            "extra": "mean: 38.36286833333702 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 3.3541520932485156,
            "unit": "iter/sec",
            "range": "stddev: 0.027251047187280525",
            "extra": "mean: 298.13794133333244 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 17.164764482726536,
            "unit": "iter/sec",
            "range": "stddev: 0.00039773654282223816",
            "extra": "mean: 58.25888266665894 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 3.683487270359065,
            "unit": "iter/sec",
            "range": "stddev: 0.0008404341061425992",
            "extra": "mean: 271.4818666666711 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 524.7338855827775,
            "unit": "iter/sec",
            "range": "stddev: 0.000019398700778197315",
            "extra": "mean: 1.9057278888886406 msec\nrounds: 9"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 68.18559008468539,
            "unit": "iter/sec",
            "range": "stddev: 0.00006440638061106273",
            "extra": "mean: 14.665855333333866 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 62.265365940427586,
            "unit": "iter/sec",
            "range": "stddev: 0.0004921413388470496",
            "extra": "mean: 16.060292666660796 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 55.25393761199592,
            "unit": "iter/sec",
            "range": "stddev: 0.00001941507389363561",
            "extra": "mean: 18.0982576666698 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "6e39e6467a172fbe8bfef8d5c9b21647efe2ab26",
          "message": "Merge pull request #208 from QILPCM-IFLP-CONICET/long_range_geometry\n\nImplement PAIRTERM",
          "timestamp": "2026-12-14T00:01:06-03:00",
          "tree_id": "1ae230b601fd970230d5612dbdc297dbd9327fd2",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/6e39e6467a172fbe8bfef8d5c9b21647efe2ab26"
        },
        "date": 1797217304361,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 1064.4964884423418,
            "unit": "iter/sec",
            "range": "stddev: 0.000027587804533438803",
            "extra": "mean: 939.4112717678212 usec\nrounds: 379"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 616.358306341585,
            "unit": "iter/sec",
            "range": "stddev: 0.00004801092979944011",
            "extra": "mean: 1.6224329090907088 msec\nrounds: 11"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 2017.0422589834284,
            "unit": "iter/sec",
            "range": "stddev: 0.00004225978912559534",
            "extra": "mean: 495.7754333337524 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 209.25918534038968,
            "unit": "iter/sec",
            "range": "stddev: 0.00006987248894546659",
            "extra": "mean: 4.7787627499999985 msec\nrounds: 4"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 102.9014363394072,
            "unit": "iter/sec",
            "range": "stddev: 0.0004516082766274161",
            "extra": "mean: 9.718037333333504 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 22.570025309123825,
            "unit": "iter/sec",
            "range": "stddev: 0.0014946059831550515",
            "extra": "mean: 44.30655199999952 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 3.03210359755212,
            "unit": "iter/sec",
            "range": "stddev: 0.02268601877069423",
            "extra": "mean: 329.8040346666653 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 16.044614296296967,
            "unit": "iter/sec",
            "range": "stddev: 0.0005251002943455158",
            "extra": "mean: 62.32620999999957 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 3.4887971137032503,
            "unit": "iter/sec",
            "range": "stddev: 0.001758024627397231",
            "extra": "mean: 286.63174366666766 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 475.07237199724216,
            "unit": "iter/sec",
            "range": "stddev: 0.000021233092111550932",
            "extra": "mean: 2.104942444444665 msec\nrounds: 9"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 58.79237867340225,
            "unit": "iter/sec",
            "range": "stddev: 0.0002956546408048673",
            "extra": "mean: 17.009007333333177 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 54.9631112330752,
            "unit": "iter/sec",
            "range": "stddev: 0.0003420384862299251",
            "extra": "mean: 18.194021000001708 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 47.04291084973262,
            "unit": "iter/sec",
            "range": "stddev: 0.0010046124872296715",
            "extra": "mean: 21.25718799999987 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "48bcb191c37a44a0f521e8a5b70ebfaf91d40679",
          "message": "Merge pull request #210 from QILPCM-IFLP-CONICET/fast_path_quadraticform_expect\n\nmore on improving performance of variance evaluation",
          "timestamp": "2026-12-14T07:47:00-03:00",
          "tree_id": "9f48566a023af71897d879e8470bb0282104fb38",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/48bcb191c37a44a0f521e8a5b70ebfaf91d40679"
        },
        "date": 1797245264801,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 729.5625386470152,
            "unit": "iter/sec",
            "range": "stddev: 0.00007941898336416956",
            "extra": "mean: 1.3706844129558997 msec\nrounds: 247"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 400.25350055451406,
            "unit": "iter/sec",
            "range": "stddev: 0.0000447262055488619",
            "extra": "mean: 2.498416625000388 msec\nrounds: 8"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1287.8776722293217,
            "unit": "iter/sec",
            "range": "stddev: 0.00003486658651273898",
            "extra": "mean: 776.4712608682746 usec\nrounds: 23"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 132.22079232780086,
            "unit": "iter/sec",
            "range": "stddev: 0.00006691690838136497",
            "extra": "mean: 7.563107000000476 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 64.45872334083421,
            "unit": "iter/sec",
            "range": "stddev: 0.00046139912158401475",
            "extra": "mean: 15.51380400000113 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 13.828388026743847,
            "unit": "iter/sec",
            "range": "stddev: 0.00024552943049924945",
            "extra": "mean: 72.31500866666589 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.9299783065227372,
            "unit": "iter/sec",
            "range": "stddev: 0.032042762268377566",
            "extra": "mean: 518.1405390000009 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 10.822549084048081,
            "unit": "iter/sec",
            "range": "stddev: 0.000708339634527829",
            "extra": "mean: 92.39967333333254 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.2948327340825085,
            "unit": "iter/sec",
            "range": "stddev: 0.003955538532142048",
            "extra": "mean: 435.76160700000105 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 240.5810127689585,
            "unit": "iter/sec",
            "range": "stddev: 0.00010168262724039129",
            "extra": "mean: 4.156604000002062 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 36.06283299518539,
            "unit": "iter/sec",
            "range": "stddev: 0.00047980842552703827",
            "extra": "mean: 27.729379999999065 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 33.613346703674154,
            "unit": "iter/sec",
            "range": "stddev: 0.000466554120401542",
            "extra": "mean: 29.750087333335767 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 30.27794090018373,
            "unit": "iter/sec",
            "range": "stddev: 0.00014060696708171534",
            "extra": "mean: 33.02734500000071 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "7e040162cac7c9012f661057d057814ebab9c44e",
          "message": "Merge pull request #211 from QILPCM-IFLP-CONICET/faster_rpa\n\ndecompose two body operators without passing through as_sum_of_products",
          "timestamp": "2026-12-14T08:45:45-03:00",
          "tree_id": "5b7c6e0fbfc1806483839c8aa510eaf0b6717248",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/7e040162cac7c9012f661057d057814ebab9c44e"
        },
        "date": 1797248792423,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 728.8703540308344,
            "unit": "iter/sec",
            "range": "stddev: 0.00002800313361801533",
            "extra": "mean: 1.371986107638692 msec\nrounds: 288"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 403.29340145802723,
            "unit": "iter/sec",
            "range": "stddev: 0.00004687197720227028",
            "extra": "mean: 2.4795843333530834 msec\nrounds: 6"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1349.386155799175,
            "unit": "iter/sec",
            "range": "stddev: 0.00004091099847788286",
            "extra": "mean: 741.0777083360168 usec\nrounds: 24"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 129.4389301301895,
            "unit": "iter/sec",
            "range": "stddev: 0.0002114107217762526",
            "extra": "mean: 7.725651000005958 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 66.11386659005083,
            "unit": "iter/sec",
            "range": "stddev: 0.0007029379065415459",
            "extra": "mean: 15.12542000002289 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 14.087323911796053,
            "unit": "iter/sec",
            "range": "stddev: 0.0003680937521829595",
            "extra": "mean: 70.98580300000397 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.972178006283539,
            "unit": "iter/sec",
            "range": "stddev: 0.02716852312440306",
            "extra": "mean: 507.0536213333222 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 11.108253656851074,
            "unit": "iter/sec",
            "range": "stddev: 0.0004355089689171256",
            "extra": "mean: 90.02315133335514 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.31934382040004,
            "unit": "iter/sec",
            "range": "stddev: 0.001882512380309945",
            "extra": "mean: 431.15642933332765 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 248.37105841253035,
            "unit": "iter/sec",
            "range": "stddev: 0.00004423394293400376",
            "extra": "mean: 4.026234000014028 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 79.16778612097472,
            "unit": "iter/sec",
            "range": "stddev: 0.00026355881358889585",
            "extra": "mean: 12.631400333361853 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 81.1881594864215,
            "unit": "iter/sec",
            "range": "stddev: 0.0000707119804504352",
            "extra": "mean: 12.317066999988432 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 60.740327406604926,
            "unit": "iter/sec",
            "range": "stddev: 0.0005436667298919155",
            "extra": "mean: 16.46352666665507 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "eedb4572311ec9a81abe4c2d5d81688b30272bd3",
          "message": "Merge pull request #213 from QILPCM-IFLP-CONICET/periodic_1\n\nimplement periodic couplings",
          "timestamp": "2026-12-14T10:11:17-03:00",
          "tree_id": "21d0f7e9688e066ff8cf5a97c1c77bd4f548b6ae",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/eedb4572311ec9a81abe4c2d5d81688b30272bd3"
        },
        "date": 1797253907255,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 1201.8066052244917,
            "unit": "iter/sec",
            "range": "stddev: 0.00013485443196377674",
            "extra": "mean: 832.0806323187122 usec\nrounds: 427"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 820.7644975756548,
            "unit": "iter/sec",
            "range": "stddev: 0.000025636036664175547",
            "extra": "mean: 1.2183762857113882 msec\nrounds: 14"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 3065.350200939954,
            "unit": "iter/sec",
            "range": "stddev: 0.00001854042438945949",
            "extra": "mean: 326.226999999335 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 284.0087321328475,
            "unit": "iter/sec",
            "range": "stddev: 0.000020969368415109237",
            "extra": "mean: 3.521018499995421 msec\nrounds: 6"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 140.31019872275965,
            "unit": "iter/sec",
            "range": "stddev: 0.00011597038296160172",
            "extra": "mean: 7.127065666665544 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 31.635267802195706,
            "unit": "iter/sec",
            "range": "stddev: 0.000307934457052733",
            "extra": "mean: 31.61029033332833 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 3.912092807391318,
            "unit": "iter/sec",
            "range": "stddev: 0.03144534095418762",
            "extra": "mean: 255.61765766667105 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 21.16455180823171,
            "unit": "iter/sec",
            "range": "stddev: 0.00044049478145219813",
            "extra": "mean: 47.24881533333777 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 4.55485204718549,
            "unit": "iter/sec",
            "range": "stddev: 0.005350525131110336",
            "extra": "mean: 219.54609933332847 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 640.9383337208214,
            "unit": "iter/sec",
            "range": "stddev: 0.00003650897830420092",
            "extra": "mean: 1.5602124999993805 msec\nrounds: 12"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 219.03855043446248,
            "unit": "iter/sec",
            "range": "stddev: 0.000053753293098259115",
            "extra": "mean: 4.565406399999006 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 177.47555662430884,
            "unit": "iter/sec",
            "range": "stddev: 0.00005394653130952177",
            "extra": "mean: 5.6345787500013955 msec\nrounds: 4"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 127.1676413287755,
            "unit": "iter/sec",
            "range": "stddev: 0.000058103548336944456",
            "extra": "mean: 7.863635666675842 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "99f59cac942e75ba0046a9611a4a8d76e72c8424",
          "message": "Merge pull request #215 from QILPCM-IFLP-CONICET/fix_lattices\n\nfix lattice parsing. Add pyroclore lattice to the library",
          "timestamp": "2026-12-14T16:30:15-03:00",
          "tree_id": "5af892aa68e05e20bb5dc15dd7fb49cdfe61b236",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/99f59cac942e75ba0046a9611a4a8d76e72c8424"
        },
        "date": 1797276663606,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 729.2075803825517,
            "unit": "iter/sec",
            "range": "stddev: 0.00002461303701647926",
            "extra": "mean: 1.371351624561263 msec\nrounds: 285"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 414.56411407651524,
            "unit": "iter/sec",
            "range": "stddev: 0.000040954306134811336",
            "extra": "mean: 2.412172124998335 msec\nrounds: 8"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1344.9574267720216,
            "unit": "iter/sec",
            "range": "stddev: 0.00004611394927640209",
            "extra": "mean: 743.5179583342351 usec\nrounds: 24"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 134.18466045690545,
            "unit": "iter/sec",
            "range": "stddev: 0.0000655379610004799",
            "extra": "mean: 7.452416666666295 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 67.58168818290171,
            "unit": "iter/sec",
            "range": "stddev: 0.000419118835761603",
            "extra": "mean: 14.79690766666882 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 14.08018098927394,
            "unit": "iter/sec",
            "range": "stddev: 0.0003304331634938589",
            "extra": "mean: 71.02181433333736 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.921392818576454,
            "unit": "iter/sec",
            "range": "stddev: 0.035812791955647086",
            "extra": "mean: 520.4557810000002 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 11.236129321391548,
            "unit": "iter/sec",
            "range": "stddev: 0.00033753911452358005",
            "extra": "mean: 88.99861966666596 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.301427136140251,
            "unit": "iter/sec",
            "range": "stddev: 0.0017963914880839342",
            "extra": "mean: 434.5129959999999 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 250.33834478979634,
            "unit": "iter/sec",
            "range": "stddev: 0.00002385734754096354",
            "extra": "mean: 3.9945938000016668 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 94.52542157233727,
            "unit": "iter/sec",
            "range": "stddev: 0.00008735704934400169",
            "extra": "mean: 10.579164666668342 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 81.61034179308557,
            "unit": "iter/sec",
            "range": "stddev: 0.00009972246749420511",
            "extra": "mean: 12.25334900000045 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 61.543398897091485,
            "unit": "iter/sec",
            "range": "stddev: 0.00008960513459532317",
            "extra": "mean: 16.248696333332663 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "b7cc046152d0902031b5190b26b15219da379b17",
          "message": "Merge pull request #214 from QILPCM-IFLP-CONICET/mpo_two_body_operators\n\nimprove handling two-body operators in mpos",
          "timestamp": "2026-12-14T18:29:12-03:00",
          "tree_id": "7d24846170d477f6baa658bba62218caf65a6847",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/b7cc046152d0902031b5190b26b15219da379b17"
        },
        "date": 1797283786207,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 1225.2957760072932,
            "unit": "iter/sec",
            "range": "stddev: 0.000027365115438607407",
            "extra": "mean: 816.1294763118876 usec\nrounds: 380"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 800.733669143893,
            "unit": "iter/sec",
            "range": "stddev: 0.00004923057235230778",
            "extra": "mean: 1.2488546923088086 msec\nrounds: 13"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 2882.920005885286,
            "unit": "iter/sec",
            "range": "stddev: 0.00003085990091375526",
            "extra": "mean: 346.8705333337615 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 268.9959926331569,
            "unit": "iter/sec",
            "range": "stddev: 0.00010101676813429189",
            "extra": "mean: 3.7175274999867725 msec\nrounds: 4"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 131.30159578294928,
            "unit": "iter/sec",
            "range": "stddev: 0.00027186309897970243",
            "extra": "mean: 7.616053666652078 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 29.3411058574685,
            "unit": "iter/sec",
            "range": "stddev: 0.0006356772168077883",
            "extra": "mean: 34.08187833334372 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 3.4759611696247235,
            "unit": "iter/sec",
            "range": "stddev: 0.04702819553529208",
            "extra": "mean: 287.6902103333805 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 19.61355850255694,
            "unit": "iter/sec",
            "range": "stddev: 0.00011292687595021576",
            "extra": "mean: 50.98513866668478 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 4.297797912928928,
            "unit": "iter/sec",
            "range": "stddev: 0.0023909443985974522",
            "extra": "mean: 232.67729666667947 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 636.2408177807076,
            "unit": "iter/sec",
            "range": "stddev: 0.000020537297463594782",
            "extra": "mean: 1.5717319166791792 msec\nrounds: 12"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 198.6215367405723,
            "unit": "iter/sec",
            "range": "stddev: 0.000049804604887306896",
            "extra": "mean: 5.034700750030652 msec\nrounds: 4"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 161.17713463815295,
            "unit": "iter/sec",
            "range": "stddev: 0.00012857871305765466",
            "extra": "mean: 6.204353999995267 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 114.10135258045304,
            "unit": "iter/sec",
            "range": "stddev: 0.00018320611328004604",
            "extra": "mean: 8.764137999984692 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "9bb1dc9d7771f6993642a3c9e77339ff870086a6",
          "message": "Merge pull request #216 from QILPCM-IFLP-CONICET/site-order\n\nimprove site order for MPS and fermions",
          "timestamp": "2026-12-14T23:33:42-03:00",
          "tree_id": "67c075dbccbdd8ba0ff8a8363676d7c2ea185031",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/9bb1dc9d7771f6993642a3c9e77339ff870086a6"
        },
        "date": 1797302068392,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 730.0301482472673,
            "unit": "iter/sec",
            "range": "stddev: 0.000018570987621534826",
            "extra": "mean: 1.3698064421050342 msec\nrounds: 285"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 402.8005687773515,
            "unit": "iter/sec",
            "range": "stddev: 0.00001663025379212781",
            "extra": "mean: 2.482618142857567 msec\nrounds: 7"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1320.2788560979232,
            "unit": "iter/sec",
            "range": "stddev: 0.0000342758968059908",
            "extra": "mean: 757.415749999583 usec\nrounds: 24"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 131.53889723574798,
            "unit": "iter/sec",
            "range": "stddev: 0.000014467298157939265",
            "extra": "mean: 7.60231400000085 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 67.64196763810115,
            "unit": "iter/sec",
            "range": "stddev: 0.0004456454369356752",
            "extra": "mean: 14.783721333332759 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 13.78836874433092,
            "unit": "iter/sec",
            "range": "stddev: 0.000668688978754922",
            "extra": "mean: 72.52489533333299 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.8921290361741614,
            "unit": "iter/sec",
            "range": "stddev: 0.0331008830188501",
            "extra": "mean: 528.5051816666667 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 10.672096135892529,
            "unit": "iter/sec",
            "range": "stddev: 0.00209808106419958",
            "extra": "mean: 93.70230433333404 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.3035013616130793,
            "unit": "iter/sec",
            "range": "stddev: 0.0014386534606921815",
            "extra": "mean: 434.12173166666906 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 245.15687686610883,
            "unit": "iter/sec",
            "range": "stddev: 0.00006690342811361741",
            "extra": "mean: 4.079020800000421 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 90.26551420470398,
            "unit": "iter/sec",
            "range": "stddev: 0.0001857375614786909",
            "extra": "mean: 11.078428000002324 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 77.3652410969019,
            "unit": "iter/sec",
            "range": "stddev: 0.0001736493924036677",
            "extra": "mean: 12.92570133333489 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 59.52332648729326,
            "unit": "iter/sec",
            "range": "stddev: 0.0001587755526234112",
            "extra": "mean: 16.8001363333327 msec\nrounds: 3"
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
          "id": "0d2dfc4efdcfeef9a28bd55973c611de17a27960",
          "message": "fix code examples",
          "timestamp": "2026-12-14T23:51:54-03:00",
          "tree_id": "d3a6107fac024c2e64e9791b12c8ce3a956eec64",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/0d2dfc4efdcfeef9a28bd55973c611de17a27960"
        },
        "date": 1797303161505,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 728.2877244798832,
            "unit": "iter/sec",
            "range": "stddev: 0.00004481725167014307",
            "extra": "mean: 1.3730836953405523 msec\nrounds: 279"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 399.9094833450411,
            "unit": "iter/sec",
            "range": "stddev: 0.00003210886132834956",
            "extra": "mean: 2.5005658571422322 msec\nrounds: 7"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1330.6474952893884,
            "unit": "iter/sec",
            "range": "stddev: 0.00003919223386841554",
            "extra": "mean: 751.5138333330876 usec\nrounds: 24"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 131.32644923011006,
            "unit": "iter/sec",
            "range": "stddev: 0.00020998920904710075",
            "extra": "mean: 7.614612333329755 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 67.3822088238473,
            "unit": "iter/sec",
            "range": "stddev: 0.00048026532005564373",
            "extra": "mean: 14.840712666665942 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 13.946509084874165,
            "unit": "iter/sec",
            "range": "stddev: 0.00043664270481343217",
            "extra": "mean: 71.70253100000205 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.8995277109276048,
            "unit": "iter/sec",
            "range": "stddev: 0.044789201084370886",
            "extra": "mean: 526.4466499999969 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 10.763251319474634,
            "unit": "iter/sec",
            "range": "stddev: 0.00038986479694006013",
            "extra": "mean: 92.90872900000362 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.303802215372923,
            "unit": "iter/sec",
            "range": "stddev: 0.0005441430801076013",
            "extra": "mean: 434.0650396666656 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 247.1609395253136,
            "unit": "iter/sec",
            "range": "stddev: 0.000059399905510994",
            "extra": "mean: 4.0459467500024715 msec\nrounds: 4"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 94.62358862608698,
            "unit": "iter/sec",
            "range": "stddev: 0.00007563755795976851",
            "extra": "mean: 10.568189333334033 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 80.92039504690396,
            "unit": "iter/sec",
            "range": "stddev: 0.00005556918822974564",
            "extra": "mean: 12.35782399999863 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 61.56802555713664,
            "unit": "iter/sec",
            "range": "stddev: 0.00006984561663823821",
            "extra": "mean: 16.24219699999922 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "1bfd69cc487cfe5aaa2ca2ec0319063bb0a2f519",
          "message": "Merge pull request #217 from QILPCM-IFLP-CONICET/ewald\n\nSupport Ewald sums for periodic 3D lattices",
          "timestamp": "2026-12-15T07:54:51-03:00",
          "tree_id": "7f4d3ff673630850146fd2d192ad502ed9305ec6",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/1bfd69cc487cfe5aaa2ca2ec0319063bb0a2f519"
        },
        "date": 1797332143114,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 464.83624374207545,
            "unit": "iter/sec",
            "range": "stddev: 0.0006202905067865058",
            "extra": "mean: 2.151295243137004 msec\nrounds: 255"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 408.82338993157964,
            "unit": "iter/sec",
            "range": "stddev: 0.00008671134436123487",
            "extra": "mean: 2.446043999995595 msec\nrounds: 6"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1341.8337757576205,
            "unit": "iter/sec",
            "range": "stddev: 0.0002785090752202871",
            "extra": "mean: 745.2487916660052 usec\nrounds: 24"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 143.3625299090537,
            "unit": "iter/sec",
            "range": "stddev: 0.0001462499812849047",
            "extra": "mean: 6.9753233333311 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 65.5930311864659,
            "unit": "iter/sec",
            "range": "stddev: 0.0003907525445548649",
            "extra": "mean: 15.245522000000733 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 15.54944508436188,
            "unit": "iter/sec",
            "range": "stddev: 0.0005895869042119145",
            "extra": "mean: 64.31097666666592 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 2.0098507905665994,
            "unit": "iter/sec",
            "range": "stddev: 0.040961050328827166",
            "extra": "mean: 497.54937266665894 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 9.542801607569558,
            "unit": "iter/sec",
            "range": "stddev: 0.00013462749278594815",
            "extra": "mean: 104.79102899999286 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.0895484674308533,
            "unit": "iter/sec",
            "range": "stddev: 0.0013072800622911998",
            "extra": "mean: 478.57229233333953 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 256.7760239804952,
            "unit": "iter/sec",
            "range": "stddev: 0.00002050744533558333",
            "extra": "mean: 3.894444599998792 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 105.78930564615577,
            "unit": "iter/sec",
            "range": "stddev: 0.00019445094482470476",
            "extra": "mean: 9.45275133334178 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 87.76426588398208,
            "unit": "iter/sec",
            "range": "stddev: 0.00016967044987924193",
            "extra": "mean: 11.394158999995815 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 63.84046489135766,
            "unit": "iter/sec",
            "range": "stddev: 0.00015030527455055985",
            "extra": "mean: 15.664046333336994 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "ab2ec845c786ad131d01857726b807011e56dc68",
          "message": "Merge pull request #218 from QILPCM-IFLP-CONICET/system_from_system\n\nparms in SystemDescriptors are immutable",
          "timestamp": "2026-12-15T08:30:33-03:00",
          "tree_id": "ca8332b7c4e6bef7a34bcd63002cf8c69c5a5138",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/ab2ec845c786ad131d01857726b807011e56dc68"
        },
        "date": 1797334277985,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 727.396327705377,
            "unit": "iter/sec",
            "range": "stddev: 0.000022564433935398207",
            "extra": "mean: 1.3747663576396798 msec\nrounds: 288"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 416.43814623509286,
            "unit": "iter/sec",
            "range": "stddev: 0.00002065273359903854",
            "extra": "mean: 2.4013169999932416 msec\nrounds: 8"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1314.3601416145152,
            "unit": "iter/sec",
            "range": "stddev: 0.0001129437219678653",
            "extra": "mean: 760.826480002379 usec\nrounds: 25"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 133.86271575361505,
            "unit": "iter/sec",
            "range": "stddev: 0.00010243555340305224",
            "extra": "mean: 7.47033999997863 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 67.52850749717429,
            "unit": "iter/sec",
            "range": "stddev: 0.00013414483466896222",
            "extra": "mean: 14.808560666646523 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 14.315444259512837,
            "unit": "iter/sec",
            "range": "stddev: 0.0005940306387739661",
            "extra": "mean: 69.85462566664562 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.9932345208669286,
            "unit": "iter/sec",
            "range": "stddev: 0.03138689579825969",
            "extra": "mean: 501.6971106666688 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 10.99176444613515,
            "unit": "iter/sec",
            "range": "stddev: 0.00035134223495468774",
            "extra": "mean: 90.97720433334189 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.2844149244292216,
            "unit": "iter/sec",
            "range": "stddev: 0.007633408795686675",
            "extra": "mean: 437.74884733335284 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 251.29852229041924,
            "unit": "iter/sec",
            "range": "stddev: 0.00005861182929892908",
            "extra": "mean: 3.979330999982267 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 96.35022149313862,
            "unit": "iter/sec",
            "range": "stddev: 0.00005682834269430952",
            "extra": "mean: 10.378803333329264 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 81.70796668474826,
            "unit": "iter/sec",
            "range": "stddev: 0.00011806946063168099",
            "extra": "mean: 12.23870866666251 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 62.32774299874011,
            "unit": "iter/sec",
            "range": "stddev: 0.00012516224578006246",
            "extra": "mean: 16.04421966667739 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "6d0465a376fdbd1c10ae13b20deed79a474ce45b",
          "message": "Merge pull request #220 from QILPCM-IFLP-CONICET/graph_warnings\n\nadd warnings for inconsistencies in lattice definitions",
          "timestamp": "2026-12-16T17:34:11-03:00",
          "tree_id": "7cade84511837e2c1abcf22b2391e6f4310e416c",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/6d0465a376fdbd1c10ae13b20deed79a474ce45b"
        },
        "date": 1797453300944,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 851.3072445780855,
            "unit": "iter/sec",
            "range": "stddev: 0.00003027055739732249",
            "extra": "mean: 1.1746640315455177 msec\nrounds: 317"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 580.3462380479536,
            "unit": "iter/sec",
            "range": "stddev: 0.00002971285666567356",
            "extra": "mean: 1.723109299999237 msec\nrounds: 10"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1876.041554821707,
            "unit": "iter/sec",
            "range": "stddev: 0.00021734555068314709",
            "extra": "mean: 533.0372333330521 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 190.32017324838455,
            "unit": "iter/sec",
            "range": "stddev: 0.0000657599686858577",
            "extra": "mean: 5.25430375000191 msec\nrounds: 4"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 94.56127069164816,
            "unit": "iter/sec",
            "range": "stddev: 0.0002901401242609869",
            "extra": "mean: 10.575154000001419 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 22.237929448328902,
            "unit": "iter/sec",
            "range": "stddev: 0.00043260606798651283",
            "extra": "mean: 44.96821533333654 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 2.7640247456317506,
            "unit": "iter/sec",
            "range": "stddev: 0.04626174278644816",
            "extra": "mean: 361.7912616666672 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 14.420752616675278,
            "unit": "iter/sec",
            "range": "stddev: 0.0004100124742977293",
            "extra": "mean: 69.3445083333349 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.983414693521647,
            "unit": "iter/sec",
            "range": "stddev: 0.0015043979024013429",
            "extra": "mean: 335.18638966666475 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 442.40667016561713,
            "unit": "iter/sec",
            "range": "stddev: 0.00003854843622527755",
            "extra": "mean: 2.2603637499987173 msec\nrounds: 8"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 148.54840724660818,
            "unit": "iter/sec",
            "range": "stddev: 0.00004451602388234026",
            "extra": "mean: 6.731812333335085 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 118.5824933344867,
            "unit": "iter/sec",
            "range": "stddev: 0.00007710911422855157",
            "extra": "mean: 8.432947999999385 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 88.58409660343945,
            "unit": "iter/sec",
            "range": "stddev: 0.00007630020132466944",
            "extra": "mean: 11.288707999999778 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "aae4915a92aea9ed9afb69bbd6cf5b061360b15c",
          "message": "Merge pull request #219 from QILPCM-IFLP-CONICET/exporter_alps\n\nExporter alps",
          "timestamp": "2026-12-17T08:20:56-03:00",
          "tree_id": "f0b7b373f9273fe10b95e1982c2615618da7fb3d",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/aae4915a92aea9ed9afb69bbd6cf5b061360b15c"
        },
        "date": 1797506504564,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 1103.1627085947036,
            "unit": "iter/sec",
            "range": "stddev: 0.000023674086395205843",
            "extra": "mean: 906.4845939851243 usec\nrounds: 399"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 695.3726139628225,
            "unit": "iter/sec",
            "range": "stddev: 0.00002095325010249183",
            "extra": "mean: 1.438077916674274 msec\nrounds: 12"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 2365.10691546521,
            "unit": "iter/sec",
            "range": "stddev: 0.000028441282458820318",
            "extra": "mean: 422.81386666331855 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 236.1399431422684,
            "unit": "iter/sec",
            "range": "stddev: 0.000036115311979577455",
            "extra": "mean: 4.234776999999212 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 119.5482987080678,
            "unit": "iter/sec",
            "range": "stddev: 0.00020703467075775542",
            "extra": "mean: 8.364820000006526 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 26.75475187134846,
            "unit": "iter/sec",
            "range": "stddev: 0.00011798350409217097",
            "extra": "mean: 37.376537999998995 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 3.4463943882221524,
            "unit": "iter/sec",
            "range": "stddev: 0.026551962619476222",
            "extra": "mean: 290.15831833334005 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 16.91851559583328,
            "unit": "iter/sec",
            "range": "stddev: 0.00019260400765183918",
            "extra": "mean: 59.10684033333761 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 3.6587014589466973,
            "unit": "iter/sec",
            "range": "stddev: 0.0013493946774195572",
            "extra": "mean: 273.32101600000175 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 517.5953699234899,
            "unit": "iter/sec",
            "range": "stddev: 0.000031333352230164414",
            "extra": "mean: 1.9320110999984763 msec\nrounds: 10"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 183.29121835738164,
            "unit": "iter/sec",
            "range": "stddev: 0.000060905992883106347",
            "extra": "mean: 5.455798749999019 msec\nrounds: 4"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 151.0402747883946,
            "unit": "iter/sec",
            "range": "stddev: 0.00002930076354116863",
            "extra": "mean: 6.620750666674742 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 111.82947466364188,
            "unit": "iter/sec",
            "range": "stddev: 0.00006851977086992213",
            "extra": "mean: 8.942186333323813 msec\nrounds: 3"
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
          "id": "a33b84a728eee7202277dabad52e265077086d73",
          "message": "RPAGibbsDensityOperator does not require a system (it is read from the operator)",
          "timestamp": "2026-12-17T10:13:48-03:00",
          "tree_id": "9153663e9d1e80f8f122fdd27aac2cf5b6ff1c82",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/a33b84a728eee7202277dabad52e265077086d73"
        },
        "date": 1797513288844,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 730.382948706888,
            "unit": "iter/sec",
            "range": "stddev: 0.000029300509330679924",
            "extra": "mean: 1.3691447777778185 msec\nrounds: 288"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 414.1572619315838,
            "unit": "iter/sec",
            "range": "stddev: 0.000018692208423426236",
            "extra": "mean: 2.41454175000122 msec\nrounds: 8"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1355.610680108219,
            "unit": "iter/sec",
            "range": "stddev: 0.00003408496547868171",
            "extra": "mean: 737.6749200000177 usec\nrounds: 25"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 134.14145511552297,
            "unit": "iter/sec",
            "range": "stddev: 0.00013287675596382177",
            "extra": "mean: 7.454817000000465 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 68.4252940394607,
            "unit": "iter/sec",
            "range": "stddev: 0.0002792469228391871",
            "extra": "mean: 14.61447866666532 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 14.17240616834898,
            "unit": "iter/sec",
            "range": "stddev: 0.0004838996440101237",
            "extra": "mean: 70.55964866666642 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.9673555977418704,
            "unit": "iter/sec",
            "range": "stddev: 0.03463885919244431",
            "extra": "mean: 508.2965179999993 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 10.950444046528766,
            "unit": "iter/sec",
            "range": "stddev: 0.0005355777483589233",
            "extra": "mean: 91.32049766666721 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.324645446238864,
            "unit": "iter/sec",
            "range": "stddev: 0.00025642194743325826",
            "extra": "mean: 430.1731266666664 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 250.14405796304163,
            "unit": "iter/sec",
            "range": "stddev: 0.00005568820925145443",
            "extra": "mean: 3.997696399999029 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 95.8059538546144,
            "unit": "iter/sec",
            "range": "stddev: 0.00010202325291060847",
            "extra": "mean: 10.437764666666757 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 81.92631710892266,
            "unit": "iter/sec",
            "range": "stddev: 0.00011657066751798723",
            "extra": "mean: 12.206089999999392 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 62.44281928913177,
            "unit": "iter/sec",
            "range": "stddev: 0.00008391728260565634",
            "extra": "mean: 16.014651666665713 msec\nrounds: 3"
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
          "id": "34614cc0780a7e6cf173c40997e075df4c02a019",
          "message": "improve RPA documentation",
          "timestamp": "2026-12-17T12:27:54-03:00",
          "tree_id": "8de8d0a65f761e5fb5606f07701a3a920ff34801",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/34614cc0780a7e6cf173c40997e075df4c02a019"
        },
        "date": 1797521320213,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 723.5427045565908,
            "unit": "iter/sec",
            "range": "stddev: 0.000045755466331163305",
            "extra": "mean: 1.3820884292003617 msec\nrounds: 226"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 401.3157423252961,
            "unit": "iter/sec",
            "range": "stddev: 0.00005441663783062021",
            "extra": "mean: 2.491803571436841 msec\nrounds: 7"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1323.8157504168832,
            "unit": "iter/sec",
            "range": "stddev: 0.00003007836000314335",
            "extra": "mean: 755.3921304268284 usec\nrounds: 23"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 131.65611633011255,
            "unit": "iter/sec",
            "range": "stddev: 0.000049770688452267735",
            "extra": "mean: 7.595545333363892 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 64.23737886995012,
            "unit": "iter/sec",
            "range": "stddev: 0.0002143999427013954",
            "extra": "mean: 15.567260333341437 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 13.949319471993926,
            "unit": "iter/sec",
            "range": "stddev: 0.0008614126843995933",
            "extra": "mean: 71.68808499996733 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.9185469606788825,
            "unit": "iter/sec",
            "range": "stddev: 0.044298501550481456",
            "extra": "mean: 521.2277939999694 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 10.393329959934892,
            "unit": "iter/sec",
            "range": "stddev: 0.004917537493214869",
            "extra": "mean: 96.2155540000064 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.2473565176804646,
            "unit": "iter/sec",
            "range": "stddev: 0.012862504370604934",
            "extra": "mean: 444.9672279999959 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 246.45304773651702,
            "unit": "iter/sec",
            "range": "stddev: 0.00003469492028597344",
            "extra": "mean: 4.05756800000745 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 92.60995124166175,
            "unit": "iter/sec",
            "range": "stddev: 0.0001661513651417866",
            "extra": "mean: 10.797975666681245 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 79.76380766687069,
            "unit": "iter/sec",
            "range": "stddev: 0.00007205549681486991",
            "extra": "mean: 12.53701433332329 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 60.500692843802106,
            "unit": "iter/sec",
            "range": "stddev: 0.00012523388370420997",
            "extra": "mean: 16.52873633334669 msec\nrounds: 3"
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
          "id": "d747c4c7bdf9934ac0b3bf6855e015fdd38cb665",
          "message": "add a prefactor parameter to convex_fit_derivative",
          "timestamp": "2026-12-17T20:39:30-03:00",
          "tree_id": "c664f2415263522082b9fbd7fcd5ef6b6d25347b",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/d747c4c7bdf9934ac0b3bf6855e015fdd38cb665"
        },
        "date": 1797550820551,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 709.0911784485633,
            "unit": "iter/sec",
            "range": "stddev: 0.000021463942129400933",
            "extra": "mean: 1.4102558745518776 msec\nrounds: 279"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 404.27796839224726,
            "unit": "iter/sec",
            "range": "stddev: 0.000023117994869859392",
            "extra": "mean: 2.4735456249986854 msec\nrounds: 8"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1268.791194082337,
            "unit": "iter/sec",
            "range": "stddev: 0.0001452513865482225",
            "extra": "mean: 788.1517499995401 usec\nrounds: 24"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 130.71823657962872,
            "unit": "iter/sec",
            "range": "stddev: 0.00011013030483422964",
            "extra": "mean: 7.650041999999265 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 66.9047777973036,
            "unit": "iter/sec",
            "range": "stddev: 0.0004507043539839893",
            "extra": "mean: 14.946615666666219 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 13.878709562210933,
            "unit": "iter/sec",
            "range": "stddev: 0.000575854610916776",
            "extra": "mean: 72.05280833333443 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.921209762117906,
            "unit": "iter/sec",
            "range": "stddev: 0.028265513153509753",
            "extra": "mean: 520.5053709999987 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 10.747744517743664,
            "unit": "iter/sec",
            "range": "stddev: 0.0005440978622292247",
            "extra": "mean: 93.0427773333354 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.301588385525838,
            "unit": "iter/sec",
            "range": "stddev: 0.0019690971549267433",
            "extra": "mean: 434.4825539999988 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 242.51180535341683,
            "unit": "iter/sec",
            "range": "stddev: 0.00005717794392308673",
            "extra": "mean: 4.123510600000202 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 92.75778447289798,
            "unit": "iter/sec",
            "range": "stddev: 0.00007443250171882313",
            "extra": "mean: 10.780766333333247 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 80.06441021673263,
            "unit": "iter/sec",
            "range": "stddev: 0.00006305789999157449",
            "extra": "mean: 12.489943999999772 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 60.05313982235412,
            "unit": "iter/sec",
            "range": "stddev: 0.0001276596364973566",
            "extra": "mean: 16.651918666669967 msec\nrounds: 3"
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
          "id": "82db6d3b98e2f8b5b0aaed6e8fa11cb479b87df6",
          "message": "improve error handlign in alps interoperativity",
          "timestamp": "2026-12-18T23:37:45-03:00",
          "tree_id": "f68c750f07608f378e016e89a447f91318e72d86",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/82db6d3b98e2f8b5b0aaed6e8fa11cb479b87df6"
        },
        "date": 1797647933975,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 728.1690500074081,
            "unit": "iter/sec",
            "range": "stddev: 0.00003007048700015896",
            "extra": "mean: 1.3733074757706694 msec\nrounds: 227"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 400.9332121444348,
            "unit": "iter/sec",
            "range": "stddev: 0.00008393883141743515",
            "extra": "mean: 2.494181000000952 msec\nrounds: 7"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1334.4346867608924,
            "unit": "iter/sec",
            "range": "stddev: 0.000035486791740059194",
            "extra": "mean: 749.3810000003265 usec\nrounds: 24"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 130.87528035122992,
            "unit": "iter/sec",
            "range": "stddev: 0.0001252900737631415",
            "extra": "mean: 7.640862333332166 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 66.63699839416948,
            "unit": "iter/sec",
            "range": "stddev: 0.0004724913446601398",
            "extra": "mean: 15.006678333331061 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 13.880912505276838,
            "unit": "iter/sec",
            "range": "stddev: 0.000956036367902537",
            "extra": "mean: 72.04137333333449 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.9169983315002432,
            "unit": "iter/sec",
            "range": "stddev: 0.03981286491484851",
            "extra": "mean: 521.6488630000006 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 10.476928870181036,
            "unit": "iter/sec",
            "range": "stddev: 0.0004492322674797054",
            "extra": "mean: 95.44781800000142 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.2702473594247947,
            "unit": "iter/sec",
            "range": "stddev: 0.00025269427696695277",
            "extra": "mean: 440.48063566666445 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 242.34922872845164,
            "unit": "iter/sec",
            "range": "stddev: 0.00004727408146325957",
            "extra": "mean: 4.126276799999573 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 93.51889727002468,
            "unit": "iter/sec",
            "range": "stddev: 0.00009488015351635497",
            "extra": "mean: 10.693026000003178 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 79.79492067030648,
            "unit": "iter/sec",
            "range": "stddev: 0.00006832460798515905",
            "extra": "mean: 12.532125999996424 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 58.527917523996464,
            "unit": "iter/sec",
            "range": "stddev: 0.0008287140000847245",
            "extra": "mean: 17.08586333334002 msec\nrounds: 3"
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
          "id": "2a7f9b943996219aa7e79293013717c82fed2d42",
          "message": "DRY __init_subclass__ and register arithmetic operations",
          "timestamp": "2026-12-19T00:03:28-03:00",
          "tree_id": "583a4ff1e0f3e97cf343ea76e2ee1b2fbeeff0fb",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/2a7f9b943996219aa7e79293013717c82fed2d42"
        },
        "date": 1797649455940,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 886.9120334121532,
            "unit": "iter/sec",
            "range": "stddev: 0.00005473831647026776",
            "extra": "mean: 1.1275075343749386 msec\nrounds: 320"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 522.5301350386208,
            "unit": "iter/sec",
            "range": "stddev: 0.00007443106604293278",
            "extra": "mean: 1.9137652222222339 msec\nrounds: 9"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1750.9316616823855,
            "unit": "iter/sec",
            "range": "stddev: 0.000045006063620263465",
            "extra": "mean: 571.1245172408092 usec\nrounds: 29"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 174.87815036966208,
            "unit": "iter/sec",
            "range": "stddev: 0.00018103521909197017",
            "extra": "mean: 5.7182672500033505 msec\nrounds: 4"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 82.10304205450007,
            "unit": "iter/sec",
            "range": "stddev: 0.000450524675336062",
            "extra": "mean: 12.17981666667356 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 19.444240567981865,
            "unit": "iter/sec",
            "range": "stddev: 0.001226016423550316",
            "extra": "mean: 51.42911066666519 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 2.494322765490531,
            "unit": "iter/sec",
            "range": "stddev: 0.04126032235499117",
            "extra": "mean: 400.9104250000064 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 12.88580087829488,
            "unit": "iter/sec",
            "range": "stddev: 0.0007468863939679819",
            "extra": "mean: 77.60480000000787 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.8260648454313193,
            "unit": "iter/sec",
            "range": "stddev: 0.00484316127630456",
            "extra": "mean: 353.8489223333367 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 385.161443549121,
            "unit": "iter/sec",
            "range": "stddev: 0.00004793872075121424",
            "extra": "mean: 2.596313874995815 msec\nrounds: 8"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 137.25202505073102,
            "unit": "iter/sec",
            "range": "stddev: 0.00008432017789607068",
            "extra": "mean: 7.285866999997855 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 112.37194514526193,
            "unit": "iter/sec",
            "range": "stddev: 0.00008617142180733616",
            "extra": "mean: 8.899018333333212 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 78.26188492817522,
            "unit": "iter/sec",
            "range": "stddev: 0.0010319734884685452",
            "extra": "mean: 12.777611999988872 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "5cc7e69219f45faf3e3a21afe46fec86ac803201",
          "message": "Merge pull request #221 from QILPCM-IFLP-CONICET/maxent_tomography\n\nmaxent tomography",
          "timestamp": "2026-12-19T23:19:44-03:00",
          "tree_id": "b06b62f274e79065892c9cab8544ae2721c54785",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/5cc7e69219f45faf3e3a21afe46fec86ac803201"
        },
        "date": 1797733220197,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 1311.081352134915,
            "unit": "iter/sec",
            "range": "stddev: 0.00003717814847850013",
            "extra": "mean: 762.7291764707338 usec\nrounds: 425"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 827.0864974694053,
            "unit": "iter/sec",
            "range": "stddev: 0.000019937193690052023",
            "extra": "mean: 1.2090633846153327 msec\nrounds: 13"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 2770.6223889188277,
            "unit": "iter/sec",
            "range": "stddev: 0.00015215885474007484",
            "extra": "mean: 360.92973333339273 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 278.6139446613045,
            "unit": "iter/sec",
            "range": "stddev: 0.00006320364834560137",
            "extra": "mean: 3.589195800000766 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 139.14328274900424,
            "unit": "iter/sec",
            "range": "stddev: 0.00015167557472960453",
            "extra": "mean: 7.186836333334649 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 31.15913250440822,
            "unit": "iter/sec",
            "range": "stddev: 0.00041940186273995507",
            "extra": "mean: 32.093319666666765 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 3.92155547870616,
            "unit": "iter/sec",
            "range": "stddev: 0.004126046749431975",
            "extra": "mean: 255.0008549999987 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 20.61866340792764,
            "unit": "iter/sec",
            "range": "stddev: 0.0007967968419270311",
            "extra": "mean: 48.4997490000012 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 4.5770195865497545,
            "unit": "iter/sec",
            "range": "stddev: 0.0012896029831246248",
            "extra": "mean: 218.4827880000005 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 647.248387987688,
            "unit": "iter/sec",
            "range": "stddev: 0.000016492876701636652",
            "extra": "mean: 1.5450019166660667 msec\nrounds: 12"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 212.28385854575208,
            "unit": "iter/sec",
            "range": "stddev: 0.00009756396484819305",
            "extra": "mean: 4.710673749999117 msec\nrounds: 4"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 173.39204561386086,
            "unit": "iter/sec",
            "range": "stddev: 0.00006323762582644978",
            "extra": "mean: 5.767277250001257 msec\nrounds: 4"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 125.74954061599567,
            "unit": "iter/sec",
            "range": "stddev: 0.00004510070732651766",
            "extra": "mean: 7.952315333331702 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "3daea2e0439e1296dfc7db7af3fde6122bb40eb8",
          "message": "Merge pull request #222 from QILPCM-IFLP-CONICET/gibbs_operator_api\n\nUniformize gibbs operator API",
          "timestamp": "2026-12-28T15:04:35-03:00",
          "tree_id": "5c576da386b32106803c2c755cc481e3d568bf0f",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/3daea2e0439e1296dfc7db7af3fde6122bb40eb8"
        },
        "date": 1798481131091,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 1118.4147563969584,
            "unit": "iter/sec",
            "range": "stddev: 0.000025316178025693125",
            "extra": "mean: 894.122680589052 usec\nrounds: 407"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 689.9100029629288,
            "unit": "iter/sec",
            "range": "stddev: 0.000023437328682171645",
            "extra": "mean: 1.4494644166707833 msec\nrounds: 12"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 2156.0952597367254,
            "unit": "iter/sec",
            "range": "stddev: 0.00023326707280568577",
            "extra": "mean: 463.80140000034464 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 234.23725019622103,
            "unit": "iter/sec",
            "range": "stddev: 0.00009523852889918391",
            "extra": "mean: 4.269175800016001 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 119.31816825948931,
            "unit": "iter/sec",
            "range": "stddev: 0.0009336289436901708",
            "extra": "mean: 8.38095333331997 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 26.509743828653033,
            "unit": "iter/sec",
            "range": "stddev: 0.0005298921558294654",
            "extra": "mean: 37.721979000006435 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 3.630479698113996,
            "unit": "iter/sec",
            "range": "stddev: 0.0001419727126901421",
            "extra": "mean: 275.445694000022 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 16.898414527664656,
            "unit": "iter/sec",
            "range": "stddev: 0.00030030484976177455",
            "extra": "mean: 59.17714933332263 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 3.660660357650029,
            "unit": "iter/sec",
            "range": "stddev: 0.0007344350480199604",
            "extra": "mean: 273.174756000022 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 526.8049694769568,
            "unit": "iter/sec",
            "range": "stddev: 0.000014234887508864434",
            "extra": "mean: 1.898235700002715 msec\nrounds: 10"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 184.01065200847975,
            "unit": "iter/sec",
            "range": "stddev: 0.00008408923283328853",
            "extra": "mean: 5.4344680000042445 msec\nrounds: 4"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 150.80033507818746,
            "unit": "iter/sec",
            "range": "stddev: 0.00006288500700516976",
            "extra": "mean: 6.6312850000069075 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 107.46273532672336,
            "unit": "iter/sec",
            "range": "stddev: 0.0007314554612398757",
            "extra": "mean: 9.305551333303205 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "b4ba182fd0d8d01fa7af9861f7971cce9f663b40",
          "message": "Merge pull request #225 from QILPCM-IFLP-CONICET/test_skirm\n\nskyrmion test",
          "timestamp": "2026-12-28T16:12:22-03:00",
          "tree_id": "e2b859121cd40b4be6c1fee286bc1291dae4848f",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/b4ba182fd0d8d01fa7af9861f7971cce9f663b40"
        },
        "date": 1798485191617,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 727.112366910204,
            "unit": "iter/sec",
            "range": "stddev: 0.00007840545624403298",
            "extra": "mean: 1.3753032481752534 msec\nrounds: 274"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 426.1764690216138,
            "unit": "iter/sec",
            "range": "stddev: 0.00002771561758801876",
            "extra": "mean: 2.3464458333322114 msec\nrounds: 6"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1347.6744583442492,
            "unit": "iter/sec",
            "range": "stddev: 0.00019768129115660656",
            "extra": "mean: 742.0189600006211 usec\nrounds: 25"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 136.6040284072427,
            "unit": "iter/sec",
            "range": "stddev: 0.000026644446103840613",
            "extra": "mean: 7.320428333334424 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 70.67016279814474,
            "unit": "iter/sec",
            "range": "stddev: 0.0002682159786120639",
            "extra": "mean: 14.150243333332924 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 14.628740914655713,
            "unit": "iter/sec",
            "range": "stddev: 0.0004589642784935567",
            "extra": "mean: 68.35858300000079 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 1.9911548732379891,
            "unit": "iter/sec",
            "range": "stddev: 0.03452478403948906",
            "extra": "mean: 502.2211046666669 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 11.322486202843308,
            "unit": "iter/sec",
            "range": "stddev: 0.00031251290613595005",
            "extra": "mean: 88.31982499999687 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.3886456740669053,
            "unit": "iter/sec",
            "range": "stddev: 0.001852378189730375",
            "extra": "mean: 418.64727399999896 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 262.40418704713665,
            "unit": "iter/sec",
            "range": "stddev: 0.000032698718806107346",
            "extra": "mean: 3.8109148000003756 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 102.51288117067246,
            "unit": "iter/sec",
            "range": "stddev: 0.00004808829904801814",
            "extra": "mean: 9.75487166666511 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 84.3926343684176,
            "unit": "iter/sec",
            "range": "stddev: 0.00003983717881816417",
            "extra": "mean: 11.849375333331599 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 63.13307745637006,
            "unit": "iter/sec",
            "range": "stddev: 0.00019095613306650458",
            "extra": "mean: 15.83955733333416 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "2aa1d48a16e25329e3b66e1c64d4c665b1f02d22",
          "message": "Merge pull request #224 from QILPCM-IFLP-CONICET/gibbs_operator_api\n\nmore API",
          "timestamp": "2026-12-28T16:14:47-03:00",
          "tree_id": "e2b859121cd40b4be6c1fee286bc1291dae4848f",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/2aa1d48a16e25329e3b66e1c64d4c665b1f02d22"
        },
        "date": 1798485354937,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 840.4503426129403,
            "unit": "iter/sec",
            "range": "stddev: 0.000038465199811882106",
            "extra": "mean: 1.1898382918032058 msec\nrounds: 305"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 597.5783614963427,
            "unit": "iter/sec",
            "range": "stddev: 0.000020612552691044337",
            "extra": "mean: 1.6734206999998946 msec\nrounds: 10"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 2037.9503029535595,
            "unit": "iter/sec",
            "range": "stddev: 0.000057799260462949216",
            "extra": "mean: 490.68909999950466 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 193.178248225828,
            "unit": "iter/sec",
            "range": "stddev: 0.00008128810073705627",
            "extra": "mean: 5.176566250000292 msec\nrounds: 4"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 96.9292271570575,
            "unit": "iter/sec",
            "range": "stddev: 0.00021710153536868293",
            "extra": "mean: 10.316805666671295 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 23.08839516767254,
            "unit": "iter/sec",
            "range": "stddev: 0.0005014564099955957",
            "extra": "mean: 43.311802000000434 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 2.7049735596858993,
            "unit": "iter/sec",
            "range": "stddev: 0.05024411645479286",
            "extra": "mean: 369.6893806666708 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 14.706077208463107,
            "unit": "iter/sec",
            "range": "stddev: 0.0006778086739889916",
            "extra": "mean: 67.999099000005 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 3.0104162026235994,
            "unit": "iter/sec",
            "range": "stddev: 0.005218402466639585",
            "extra": "mean: 332.1799819999948 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 455.41996438111016,
            "unit": "iter/sec",
            "range": "stddev: 0.0000198686423323903",
            "extra": "mean: 2.1957755000023838 msec\nrounds: 8"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 151.7680983457151,
            "unit": "iter/sec",
            "range": "stddev: 0.00010176939307924359",
            "extra": "mean: 6.589000000000548 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 125.39267761943161,
            "unit": "iter/sec",
            "range": "stddev: 0.0000749798696373081",
            "extra": "mean: 7.9749473333284495 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 90.50465030995402,
            "unit": "iter/sec",
            "range": "stddev: 0.00012312444199910115",
            "extra": "mean: 11.049155999998561 msec\nrounds: 3"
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
          "id": "e96aa24991a8a99179a75e2440e56df262d2eefc",
          "message": "RPA now is <<stable>>",
          "timestamp": "2026-12-28T16:24:42-03:00",
          "tree_id": "586a9323ab3beb1e59f587efafc201cf1781be32",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/e96aa24991a8a99179a75e2440e56df262d2eefc"
        },
        "date": 1798485934495,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 837.2602894390725,
            "unit": "iter/sec",
            "range": "stddev: 0.00003154271061412501",
            "extra": "mean: 1.1943717056854037 msec\nrounds: 299"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 589.5630247294893,
            "unit": "iter/sec",
            "range": "stddev: 0.000031142661815513275",
            "extra": "mean: 1.6961715000000765 msec\nrounds: 10"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 2103.4218887973093,
            "unit": "iter/sec",
            "range": "stddev: 0.000030423711467410393",
            "extra": "mean: 475.41579999996014 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 189.34308929902696,
            "unit": "iter/sec",
            "range": "stddev: 0.00008282070542154333",
            "extra": "mean: 5.281418000002702 msec\nrounds: 4"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 94.29213558015658,
            "unit": "iter/sec",
            "range": "stddev: 0.0004344966579554549",
            "extra": "mean: 10.60533833333229 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 22.249505059759873,
            "unit": "iter/sec",
            "range": "stddev: 0.00023244270717050192",
            "extra": "mean: 44.94482000000014 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 2.6801291938410237,
            "unit": "iter/sec",
            "range": "stddev: 0.046301110053277826",
            "extra": "mean: 373.11634166666846 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 14.769015768716228,
            "unit": "iter/sec",
            "range": "stddev: 0.00038113475540421654",
            "extra": "mean: 67.70931899999748 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.9995029463677585,
            "unit": "iter/sec",
            "range": "stddev: 0.001026909451782963",
            "extra": "mean: 333.3885706666659 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 451.51983552034255,
            "unit": "iter/sec",
            "range": "stddev: 0.0000453137653993047",
            "extra": "mean: 2.2147421250000576 msec\nrounds: 8"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 153.15557926628253,
            "unit": "iter/sec",
            "range": "stddev: 0.000022664855483278562",
            "extra": "mean: 6.529308333334427 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 126.85831575287705,
            "unit": "iter/sec",
            "range": "stddev: 0.00013425826290050112",
            "extra": "mean: 7.882810000000498 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 91.80301301162127,
            "unit": "iter/sec",
            "range": "stddev: 0.00010758464120965966",
            "extra": "mean: 10.89288866666512 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "2553b27cf12d8b5c09e81d0dfb1f3d99d52bc27b",
          "message": "Merge pull request #226 from QILPCM-IFLP-CONICET/default_max_dimension\n\nMAXIMUM_GIBBS_EXACT_PARTIAL_TRACE->DEFAULT_MAXIMUM_GIBBS_EXACT_PARTIA…",
          "timestamp": "2026-12-28T23:48:57-03:00",
          "tree_id": "1b35afb0d9dea6700e061657689a4b757e90b307",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/2553b27cf12d8b5c09e81d0dfb1f3d99d52bc27b"
        },
        "date": 1798512592697,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 544.6684986776304,
            "unit": "iter/sec",
            "range": "stddev: 0.00032068154681101093",
            "extra": "mean: 1.8359791367186518 msec\nrounds: 256"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 444.71277919413546,
            "unit": "iter/sec",
            "range": "stddev: 0.000023401664178555143",
            "extra": "mean: 2.2486423750001094 msec\nrounds: 8"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1493.046464561057,
            "unit": "iter/sec",
            "range": "stddev: 0.00016065391382180858",
            "extra": "mean: 669.7715200002108 usec\nrounds: 25"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 147.76379445211765,
            "unit": "iter/sec",
            "range": "stddev: 0.00018048141901437088",
            "extra": "mean: 6.7675576666654065 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 72.01585040059899,
            "unit": "iter/sec",
            "range": "stddev: 0.0002405139098638303",
            "extra": "mean: 13.885832000002077 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 16.5084184349638,
            "unit": "iter/sec",
            "range": "stddev: 0.0008630687243096677",
            "extra": "mean: 60.575154666667665 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 2.089211749884835,
            "unit": "iter/sec",
            "range": "stddev: 0.04545186191008448",
            "extra": "mean: 478.6494236666646 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 9.94354209267411,
            "unit": "iter/sec",
            "range": "stddev: 0.00043530007470176984",
            "extra": "mean: 100.56778466666809 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.169119015384833,
            "unit": "iter/sec",
            "range": "stddev: 0.004516003867047828",
            "extra": "mean: 461.01665833333055 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 259.40178420703086,
            "unit": "iter/sec",
            "range": "stddev: 0.0000679249702749839",
            "extra": "mean: 3.8550235999991855 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 115.7059887683863,
            "unit": "iter/sec",
            "range": "stddev: 0.00017303154705944953",
            "extra": "mean: 8.642595000002492 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 94.97422067245883,
            "unit": "iter/sec",
            "range": "stddev: 0.00007143635925315553",
            "extra": "mean: 10.529172999994785 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 69.04099253698547,
            "unit": "iter/sec",
            "range": "stddev: 0.00018612896266355041",
            "extra": "mean: 14.484148666667807 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "baf79e0b09cc15cae4d0ca0a9d0fd93693243647",
          "message": "Merge pull request #227 from QILPCM-IFLP-CONICET/max_self_consistency_steps\n\nintroduce default_max_selfconsistency_steps",
          "timestamp": "2026-12-31T01:14:02-03:00",
          "tree_id": "f731707db3b32e75f67da5c9fb2418814fde1712",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/baf79e0b09cc15cae4d0ca0a9d0fd93693243647"
        },
        "date": 1798690495158,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 703.1849528786163,
            "unit": "iter/sec",
            "range": "stddev: 0.00011050416888344016",
            "extra": "mean: 1.4221009649116025 msec\nrounds: 285"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 425.34425059634947,
            "unit": "iter/sec",
            "range": "stddev: 0.000014995606919572678",
            "extra": "mean: 2.351036833336669 msec\nrounds: 6"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1341.7124888346268,
            "unit": "iter/sec",
            "range": "stddev: 0.0001800936462425854",
            "extra": "mean: 745.3161599983105 usec\nrounds: 25"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 69.22430155106446,
            "unit": "iter/sec",
            "range": "stddev: 0.00029256703530722045",
            "extra": "mean: 14.445793999991944 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 47.6313735600554,
            "unit": "iter/sec",
            "range": "stddev: 0.00015321114287744956",
            "extra": "mean: 20.994565666664283 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 14.86816148452794,
            "unit": "iter/sec",
            "range": "stddev: 0.00032291815809575757",
            "extra": "mean: 67.25781133333915 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 2.033039010479087,
            "unit": "iter/sec",
            "range": "stddev: 0.03040334651507319",
            "extra": "mean: 491.8744770000008 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 11.296946721491285,
            "unit": "iter/sec",
            "range": "stddev: 0.000746516556063326",
            "extra": "mean: 88.51949333332716 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.384139498634198,
            "unit": "iter/sec",
            "range": "stddev: 0.0012461009681235316",
            "extra": "mean: 419.4385439999924 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 257.0943779578036,
            "unit": "iter/sec",
            "range": "stddev: 0.00007116332925544409",
            "extra": "mean: 3.889622200000531 msec\nrounds: 5"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 102.0469217869346,
            "unit": "iter/sec",
            "range": "stddev: 0.00010356610278004411",
            "extra": "mean: 9.799413666665183 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 85.01654762082158,
            "unit": "iter/sec",
            "range": "stddev: 0.000050883736331362095",
            "extra": "mean: 11.762416000001016 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 64.12844431464517,
            "unit": "iter/sec",
            "range": "stddev: 0.00023392824824299666",
            "extra": "mean: 15.59370433334569 msec\nrounds: 3"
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
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "874bd07f542730d4a568810b7aedd68c579f3cc0",
          "message": "Merge pull request #229 from QILPCM-IFLP-CONICET/more_on_symmetry_breaking\n\nuse symmetry breaking mean field",
          "timestamp": "2026-12-31T09:38:05-03:00",
          "tree_id": "56ae06f23e1b4bdb5b1c0d8aa366c0f90546181b",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/874bd07f542730d4a568810b7aedd68c579f3cc0"
        },
        "date": 1798720725839,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 1237.1425647202784,
            "unit": "iter/sec",
            "range": "stddev: 0.000037809104702837976",
            "extra": "mean: 808.3142788204874 usec\nrounds: 373"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 751.3884316444426,
            "unit": "iter/sec",
            "range": "stddev: 0.00006817438338118966",
            "extra": "mean: 1.3308695714298682 msec\nrounds: 7"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 2921.051570778086,
            "unit": "iter/sec",
            "range": "stddev: 0.00004612249481665977",
            "extra": "mean: 342.3424666664232 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 143.8841881924803,
            "unit": "iter/sec",
            "range": "stddev: 0.0000681624450054831",
            "extra": "mean: 6.95003399999905 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 93.0153386944246,
            "unit": "iter/sec",
            "range": "stddev: 0.000059065080910910565",
            "extra": "mean: 10.750915000000324 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 27.646208702611542,
            "unit": "iter/sec",
            "range": "stddev: 0.0023203989671571517",
            "extra": "mean: 36.171325000000344 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 3.161681036255799,
            "unit": "iter/sec",
            "range": "stddev: 0.053648217863284144",
            "extra": "mean: 316.2874396666666 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 19.81216194920803,
            "unit": "iter/sec",
            "range": "stddev: 0.0008616920086501486",
            "extra": "mean: 50.47404733333375 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 4.323556392155409,
            "unit": "iter/sec",
            "range": "stddev: 0.003603015115389545",
            "extra": "mean: 231.29107366666565 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 665.5120033406712,
            "unit": "iter/sec",
            "range": "stddev: 0.000021722384931599382",
            "extra": "mean: 1.5026025000004495 msec\nrounds: 12"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 200.49164561334894,
            "unit": "iter/sec",
            "range": "stddev: 0.00007801049887443886",
            "extra": "mean: 4.987739000000602 msec\nrounds: 4"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 159.83737506122398,
            "unit": "iter/sec",
            "range": "stddev: 0.00007012860487045479",
            "extra": "mean: 6.256358999995844 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 113.39053810384509,
            "unit": "iter/sec",
            "range": "stddev: 0.00020183345032674828",
            "extra": "mean: 8.819078000001923 msec\nrounds: 3"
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
          "id": "77b17fa6b7791a66ac0e3e826d73525abc05ca81",
          "message": "capture warning in mean_field_reproducible test",
          "timestamp": "2026-12-31T15:35:05-03:00",
          "tree_id": "6fd5ea2a285c1569fbbb9aa01ac3e0ac137af9c9",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/77b17fa6b7791a66ac0e3e826d73525abc05ca81"
        },
        "date": 1798742154200,
        "tool": "pytest",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_reference_benchmark",
            "value": 909.9433421170505,
            "unit": "iter/sec",
            "range": "stddev: 0.00004039121752335263",
            "extra": "mean: 1.0989695222929223 msec\nrounds: 314"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 531.3140162226575,
            "unit": "iter/sec",
            "range": "stddev: 0.00006925112641664349",
            "extra": "mean: 1.8821261428588596 msec\nrounds: 7"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1832.2212971494127,
            "unit": "iter/sec",
            "range": "stddev: 0.00005500783972513335",
            "extra": "mean: 545.7856000013805 usec\nrounds: 30"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 98.28386220590558,
            "unit": "iter/sec",
            "range": "stddev: 0.00017245201489184884",
            "extra": "mean: 10.174610333332149 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 66.30393991271828,
            "unit": "iter/sec",
            "range": "stddev: 0.000293331136126795",
            "extra": "mean: 15.082059999999823 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 20.935355244821753,
            "unit": "iter/sec",
            "range": "stddev: 0.0005877457902602009",
            "extra": "mean: 47.766086999997036 msec\nrounds: 3"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 2.705484962503778,
            "unit": "iter/sec",
            "range": "stddev: 0.02795491952257436",
            "extra": "mean: 369.6195003333358 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 13.103717359945064,
            "unit": "iter/sec",
            "range": "stddev: 0.0011254150773007089",
            "extra": "mean: 76.31422233333278 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 2.91257758572717,
            "unit": "iter/sec",
            "range": "stddev: 0.0009095515811466316",
            "extra": "mean: 343.33849333333194 msec\nrounds: 3"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 401.55482026410874,
            "unit": "iter/sec",
            "range": "stddev: 0.00011843510445899128",
            "extra": "mean: 2.4903199999997128 msec\nrounds: 8"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 148.54664929264936,
            "unit": "iter/sec",
            "range": "stddev: 0.0001386092694025233",
            "extra": "mean: 6.731892000000054 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 116.65686619373257,
            "unit": "iter/sec",
            "range": "stddev: 0.00023367786947270445",
            "extra": "mean: 8.572148666665669 msec\nrounds: 3"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 87.13806948686512,
            "unit": "iter/sec",
            "range": "stddev: 0.00007362347542787552",
            "extra": "mean: 11.476040333332568 msec\nrounds: 3"
          }
        ]
      }
    ]
  }
}