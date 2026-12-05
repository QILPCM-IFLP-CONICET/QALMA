window.BENCHMARK_DATA = {
  "lastUpdate": 1796434098391,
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
      }
    ]
  }
}