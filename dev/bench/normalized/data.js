window.BENCHMARK_DATA = {
  "lastUpdate": 1798742157843,
  "repoUrl": "https://github.com/QILPCM-IFLP-CONICET/QALMA",
  "entries": {
    "QALMA benchmarks (normalized)": [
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
          "id": "0a1347be0f84223c23b1e65afa8f8aea2a85c280",
          "message": "v0.9.0 (local run: 12th Gen Intel(R) Core(TM) i5-12400)",
          "timestamp": "2026-11-24T11:53:10Z",
          "url": "https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/0a1347be0f84223c23b1e65afa8f8aea2a85c280"
        },
        "date": 1795521190000,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "unit": "time / reference (median, lower is better)",
            "value": 27.240813146653206,
            "extra": "median: 0.0270448 s; reference: 0.000992804 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "unit": "time / reference (median, lower is better)",
            "value": 1.028849128452121,
            "extra": "median: 0.00102145 s; reference: 0.000992804 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "unit": "time / reference (median, lower is better)",
            "value": 180.51142184988134,
            "extra": "median: 0.179212 s; reference: 0.000992804 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "unit": "time / reference (median, lower is better)",
            "value": 358.1651040855471,
            "extra": "median: 0.355588 s; reference: 0.000992804 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "unit": "time / reference (median, lower is better)",
            "value": 43.48128644690011,
            "extra": "median: 0.0431684 s; reference: 0.000992804 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "unit": "time / reference (median, lower is better)",
            "value": 1319.5836277931098,
            "extra": "median: 1.31009 s; reference: 0.000992804 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "unit": "time / reference (median, lower is better)",
            "value": 77.95132354682389,
            "extra": "median: 0.0773903 s; reference: 0.000992804 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "unit": "time / reference (median, lower is better)",
            "value": 338.63840949184885,
            "extra": "median: 0.336201 s; reference: 0.000992804 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "unit": "time / reference (median, lower is better)",
            "value": 2.612345180877995,
            "extra": "median: 0.00259355 s; reference: 0.000992804 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "unit": "time / reference (median, lower is better)",
            "value": 13.866018610379683,
            "extra": "median: 0.0137662 s; reference: 0.000992804 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "unit": "time / reference (median, lower is better)",
            "value": 14.628048529703317,
            "extra": "median: 0.0145228 s; reference: 0.000992804 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "unit": "time / reference (median, lower is better)",
            "value": 16.54561222173628,
            "extra": "median: 0.0164265 s; reference: 0.000992804 s"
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
        "date": 1796221045913,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_operator_to_n_body-gibbs_sz_as_product-1]",
            "value": 31.2510888656782,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.034473 s; reference: 0.0011031 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1.0063906408923537,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00111015 s; reference: 0.0011031 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_operator_to_n_body-gibbs_sz_as_product-2]",
            "value": 1.1087501331472969,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00122306 s; reference: 0.0011031 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 189.66187032429525,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.209216 s; reference: 0.0011031 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 234.5832177119982,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.258768 s; reference: 0.0011031 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 43.1534710213747,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0476025 s; reference: 0.0011031 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 730.8670113024579,
            "unit": "time / reference (median, lower is better)",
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
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0349 s; reference: 0.00109735 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1.030747682382404,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00113109 s; reference: 0.00109735 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_operator_to_n_body-gibbs_sz_as_product-2]",
            "value": 1.1292640185306075,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0012392 s; reference: 0.00109735 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 191.3980267027432,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.210031 s; reference: 0.00109735 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 236.66975197578174,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.25971 s; reference: 0.00109735 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 44.53109169267963,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0488662 s; reference: 0.00109735 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 670.0550398195393,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.735286 s; reference: 0.00109735 s"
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
        "date": 1796231588710,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_operator_to_n_body-gibbs_sz_as_product-1]",
            "value": 27.75037557665352,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0414785 s; reference: 0.0014947 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.864072525515965,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00129153 s; reference: 0.0014947 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_operator_to_n_body-gibbs_sz_as_product-2]",
            "value": 0.9561307056946323,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00142913 s; reference: 0.0014947 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 167.1747181627417,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.249876 s; reference: 0.0014947 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 208.38865887263523,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.311479 s; reference: 0.0014947 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 38.83255419224806,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0580431 s; reference: 0.0014947 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 613.4272889936506,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.916891 s; reference: 0.0014947 s"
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
        "date": 1796235634512,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_operator_to_n_body-gibbs_sz_as_product-1]",
            "value": 38.36494165959009,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0668422 s; reference: 0.00174227 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1.1967831677331782,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00208512 s; reference: 0.00174227 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_operator_to_n_body-gibbs_sz_as_product-2]",
            "value": 1.2144715552626801,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00211594 s; reference: 0.00174227 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 237.05264559601667,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.41301 s; reference: 0.00174227 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 289.16592462870096,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.503806 s; reference: 0.00174227 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 52.15049248889929,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0908604 s; reference: 0.00174227 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 741.6617734428498,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 1.29218 s; reference: 0.00174227 s"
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
        "date": 1796258543195,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_operator_to_n_body-gibbs_sz_as_product-1]",
            "value": 27.758690505242495,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0405552 s; reference: 0.00146099 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.8660847328934869,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00126534 s; reference: 0.00146099 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_operator_to_n_body-gibbs_sz_as_product-2]",
            "value": 0.9478490969475215,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0013848 s; reference: 0.00146099 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 3.227749178465343,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00471571 s; reference: 0.00146099 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 6.500027720898904,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00949648 s; reference: 0.00146099 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 38.618884715874984,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0564218 s; reference: 0.00146099 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 554.0658402406159,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.809485 s; reference: 0.00146099 s"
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
        "date": 1796258973092,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_operator_to_n_body-gibbs_sz_as_product-1]",
            "value": 39.87643624000483,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0689877 s; reference: 0.00173004 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1.29530391817325,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00224092 s; reference: 0.00173004 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_operator_to_n_body-gibbs_sz_as_product-2]",
            "value": 1.2460888142298634,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00215578 s; reference: 0.00173004 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.428036262772056,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00766067 s; reference: 0.00173004 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 8.47203182818447,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0146569 s; reference: 0.00173004 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 54.417261932807484,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0941439 s; reference: 0.00173004 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 831.7405432688324,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 1.43894 s; reference: 0.00173004 s"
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
        "date": 1796294705864,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_operator_to_n_body-gibbs_sz_as_product-1]",
            "value": 33.66611831496801,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0386585 s; reference: 0.00114829 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1.0823389561836485,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00124284 s; reference: 0.00114829 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_operator_to_n_body-gibbs_sz_as_product-2]",
            "value": 1.2017112401893448,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00137991 s; reference: 0.00114829 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 3.681766801050258,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00422774 s; reference: 0.00114829 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 7.878040390473754,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00904628 s; reference: 0.00114829 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 41.587917686181484,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.047755 s; reference: 0.00114829 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 622.2298974979936,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.7145 s; reference: 0.00114829 s"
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
        "date": 1796302911931,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_operator_to_n_body-gibbs_sz_as_product-1]",
            "value": 27.49055630229837,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0415574 s; reference: 0.0015117 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.8502873593614175,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00128538 s; reference: 0.0015117 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_operator_to_n_body-gibbs_sz_as_product-2]",
            "value": 0.9212500396894127,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00139265 s; reference: 0.0015117 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 2.925696039413111,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00442276 s; reference: 0.0015117 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 6.07297035911511,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00918049 s; reference: 0.0015117 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 37.836608021682515,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0571974 s; reference: 0.0015117 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 568.603152352837,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.859555 s; reference: 0.0015117 s"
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
        "date": 1796347487055,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_operator_to_n_body-gibbs_sz_as_product-1]",
            "value": 27.79685238418143,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.053504 s; reference: 0.00192482 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.857702166744622,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00165092 s; reference: 0.00192482 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_operator_to_n_body-gibbs_sz_as_product-2]",
            "value": 0.9808891419539525,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00188804 s; reference: 0.00192482 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 3.6093197189020234,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0069473 s; reference: 0.00192482 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 6.728671014754801,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0129515 s; reference: 0.00192482 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 38.5316205860776,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0741665 s; reference: 0.00192482 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 518.8449025398742,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.998684 s; reference: 0.00192482 s"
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
        "date": 1796349280581,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 9.66891072705859,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0146581 s; reference: 0.001516 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.4417969105604277,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.000669765 s; reference: 0.001516 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 3.520189287358232,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00533661 s; reference: 0.001516 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 7.079202402129861,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0107321 s; reference: 0.001516 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 37.78289408600753,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0572789 s; reference: 0.001516 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 499.66449912488036,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.757492 s; reference: 0.001516 s"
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
        "date": 1796381500917,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.183474509055778,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00172312 s; reference: 0.00145599 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.33806929595678786,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.000492225 s; reference: 0.00145599 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 3.5433654284395275,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00515909 s; reference: 0.00145599 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 7.170660864503978,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0104404 s; reference: 0.00145599 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 38.76840040505402,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0564463 s; reference: 0.00145599 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 480.9154106505567,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.700207 s; reference: 0.00145599 s"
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
        "date": 1796397841164,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.4437701306241415,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00155229 s; reference: 0.00107517 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.4468301203568513,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.000480417 s; reference: 0.00107517 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.143954846146659,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00445544 s; reference: 0.00107517 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 8.797299396433035,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00945857 s; reference: 0.00107517 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 47.76606703966823,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0513565 s; reference: 0.00107517 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 672.5889847922438,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.723145 s; reference: 0.00107517 s"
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
        "date": 1796407320521,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.3059891526789913,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0016604 s; reference: 0.00127137 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.374264919002034,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00047583 s; reference: 0.00127137 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 3.942701731641998,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00501265 s; reference: 0.00127137 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 7.773479626585436,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.009883 s; reference: 0.00127137 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 43.380233267534116,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0551525 s; reference: 0.00127137 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 556.951756507484,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.708094 s; reference: 0.00127137 s"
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
        "date": 1796408238608,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.17996755871,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00171423 s; reference: 0.00145278 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.33485558878990596,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.000486471 s; reference: 0.00145278 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 3.5926763783837794,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00521936 s; reference: 0.00145278 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 6.968835235349296,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0101242 s; reference: 0.00145278 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 38.44983388702624,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0558591 s; reference: 0.00145278 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 498.96878980180753,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.724891 s; reference: 0.00145278 s"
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
        "date": 1796419231235,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.1793530083346755,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00223061 s; reference: 0.00189138 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.33824534355566493,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.000639752 s; reference: 0.00189138 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 3.6249720773294016,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00685622 s; reference: 0.00189138 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 6.729722592104781,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0127285 s; reference: 0.00189138 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 38.17446849122614,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0722026 s; reference: 0.00189138 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 476.9481726220519,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.902092 s; reference: 0.00189138 s"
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
        "date": 1796419788809,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.3185865338530804,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00144969 s; reference: 0.00109943 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.36528867363126666,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.000401608 s; reference: 0.00109943 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 3.8415790071952176,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00422353 s; reference: 0.00109943 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 7.405996770967461,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00814234 s; reference: 0.00109943 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 42.64991700179402,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0468904 s; reference: 0.00109943 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 654.7798076227116,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.719881 s; reference: 0.00109943 s"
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
        "date": 1796434099638,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.413629617882898,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00249565 s; reference: 0.00176542 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.4214889374744996,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.000744105 s; reference: 0.00176542 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.566146299471538,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00806117 s; reference: 0.00176542 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 8.26719930669096,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0145951 s; reference: 0.00176542 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 52.23395169426705,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0922149 s; reference: 0.00176542 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 663.7526905785851,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 1.1718 s; reference: 0.00176542 s"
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
        "date": 1796439750956,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.4363299116178556,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.002531 s; reference: 0.00176213 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.4345493924542027,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.000765731 s; reference: 0.00176213 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.352739715346849,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00767008 s; reference: 0.00176213 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 7.669454491506099,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0135145 s; reference: 0.00176213 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 51.64310394295304,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0910017 s; reference: 0.00176213 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 609.1916874308317,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 1.07347 s; reference: 0.00176213 s"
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
        "date": 1796440110494,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.4426923424301004,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00250782 s; reference: 0.00173829 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.4385049010733727,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00076225 s; reference: 0.00173829 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.525032891468031,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00786583 s; reference: 0.00173829 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 8.391953485405828,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0145877 s; reference: 0.00173829 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 54.24149323506395,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0942876 s; reference: 0.00173829 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 693.3733985011293,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 1.20529 s; reference: 0.00173829 s"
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
        "date": 1796441016688,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.27929325974598,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00196696 s; reference: 0.00153754 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.3782634965778254,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.000581595 s; reference: 0.00153754 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 3.6625345194698116,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00563129 s; reference: 0.00153754 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 7.324118168131765,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0112611 s; reference: 0.00153754 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 42.6447463412034,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0655679 s; reference: 0.00153754 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 702.8870714085607,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 1.08072 s; reference: 0.00153754 s"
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
        "date": 1796441068451,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.4171134058976664,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00243831 s; reference: 0.00172062 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.43404629504803305,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.000746827 s; reference: 0.00172062 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.38187602579652,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00753953 s; reference: 0.00172062 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 8.110286664776712,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0139547 s; reference: 0.00172062 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 52.251548282704015,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0899048 s; reference: 0.00172062 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 665.5668179302969,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 1.14518 s; reference: 0.00172062 s"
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
        "date": 1796443015597,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.2655967892975615,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00189333 s; reference: 0.001496 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.3758443365881186,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.000562262 s; reference: 0.001496 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 3.7231528539158387,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00556983 s; reference: 0.001496 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 7.293616230520678,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0109112 s; reference: 0.001496 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 42.96516704247194,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0642758 s; reference: 0.001496 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 707.147220215366,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 1.05789 s; reference: 0.001496 s"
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
        "date": 1796443519682,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.3871389040141873,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00240514 s; reference: 0.00173389 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.4204475721625766,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.000729009 s; reference: 0.00173389 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.272331315528321,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00740774 s; reference: 0.00173389 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 7.914858399174429,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0137235 s; reference: 0.00173389 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 51.27902321266319,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0889121 s; reference: 0.00173389 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 640.5498659671331,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 1.11064 s; reference: 0.00173389 s"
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
        "date": 1796469428702,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.1531494188867482,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0017151 s; reference: 0.00148732 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.3274422082079372,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.000487012 s; reference: 0.00148732 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 3.526155398757642,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00524453 s; reference: 0.00148732 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 6.5272093063801435,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00970806 s; reference: 0.00148732 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 37.8865430618906,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0563495 s; reference: 0.00148732 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 561.7406741771421,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.835489 s; reference: 0.00148732 s"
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
        "date": 1796472897211,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.3750206843184432,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00247209 s; reference: 0.00179786 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.41768948018601937,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.000750947 s; reference: 0.00179786 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.291860960233735,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00771616 s; reference: 0.00179786 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 7.92829139321212,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.014254 s; reference: 0.00179786 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 50.81648037584351,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0913609 s; reference: 0.00179786 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 736.3100464769365,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 1.32378 s; reference: 0.00179786 s"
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
        "date": 1796478496348,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.3280681513211738,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00146246 s; reference: 0.0011012 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.38312508258525674,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.000421896 s; reference: 0.0011012 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 3.9487357615016196,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00434833 s; reference: 0.0011012 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 7.795725830933222,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00858463 s; reference: 0.0011012 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 44.807745938071534,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0493421 s; reference: 0.0011012 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 625.8198450490637,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.689151 s; reference: 0.0011012 s"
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
        "date": 1796481289136,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.1260874801928833,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00110792 s; reference: 0.000983868 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.3094133006597746,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.000304422 s; reference: 0.000983868 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 3.3720573430399354,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00331766 s; reference: 0.000983868 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 6.294164311605555,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00619263 s; reference: 0.000983868 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 38.36677564137061,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0377479 s; reference: 0.000983868 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 438.6006199012584,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.431525 s; reference: 0.000983868 s"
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
        "date": 1796483007344,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.3881464062144573,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00248574 s; reference: 0.00179069 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.41984007273096857,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.000751803 s; reference: 0.00179069 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.408084820973111,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00789351 s; reference: 0.00179069 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 8.124437018363626,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0145483 s; reference: 0.00179069 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 44.421901290422646,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0795458 s; reference: 0.00179069 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 469.46494952410615,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.840666 s; reference: 0.00179069 s"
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
        "date": 1796486994708,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.143592061423529,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00174837 s; reference: 0.00152884 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.32103630338932704,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.000490813 s; reference: 0.00152884 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 3.4405888655342878,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0052601 s; reference: 0.00152884 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 6.659900525762074,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0101819 s; reference: 0.00152884 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 32.065411770276754,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0490228 s; reference: 0.00152884 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 306.9033952586182,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.469206 s; reference: 0.00152884 s"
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
        "date": 1796491846679,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.1716653218866564,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00174981 s; reference: 0.00149344 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.3278833695440826,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.000489672 s; reference: 0.00149344 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 3.5469946800449788,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00529721 s; reference: 0.00149344 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 6.602734635255324,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00986076 s; reference: 0.00149344 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 32.71227338316318,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0488537 s; reference: 0.00149344 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 277.5877791801301,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.414559 s; reference: 0.00149344 s"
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
        "date": 1796494244900,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.1531394218673316,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00172384 s; reference: 0.00149491 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.32431606204646957,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.000484823 s; reference: 0.00149491 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 3.476742731505152,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00519741 s; reference: 0.00149491 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 6.744904204877476,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.010083 s; reference: 0.00149491 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 30.150961697376584,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0450729 s; reference: 0.00149491 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 239.05671448929064,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.357368 s; reference: 0.00149491 s"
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
        "date": 1796494341307,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.3924317892293274,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00248664 s; reference: 0.00178582 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.4212506824581594,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00075228 s; reference: 0.00178582 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.178483893999216,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00746204 s; reference: 0.00178582 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 7.460906863779574,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0133239 s; reference: 0.00178582 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 40.00646087945077,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0714445 s; reference: 0.00178582 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 288.70515924030076,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.515577 s; reference: 0.00178582 s"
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
        "date": 1796514054267,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.3835213826426356,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00244076 s; reference: 0.00176416 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.41822391896362227,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.000737816 s; reference: 0.00176416 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.307922444903296,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00759989 s; reference: 0.00176416 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 7.941563289158215,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0140102 s; reference: 0.00176416 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 40.07520385004023,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.0706993 s; reference: 0.00176416 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 291.60145394607724,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.514433 s; reference: 0.00176416 s"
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
        "date": 1796516378415,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.168555343845326,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00174267 s; reference: 0.0014913 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.3243010542135157,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00048363 s; reference: 0.0014913 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 3.4810904851822753,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.00519135 s; reference: 0.0014913 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 6.737751873455278,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.010048 s; reference: 0.0014913 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 30.677285146286625,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.045749 s; reference: 0.0014913 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 235.36702117857268,
            "unit": "time / reference (median, lower is better)",
            "extra": "median: 0.351003 s; reference: 0.0014913 s"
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
        "date": 1796517531244,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.479987248671045,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00172937 s; reference: 0.0011685 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.41756475154309497,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000487926 s; reference: 0.0011685 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.517833043098684,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00527911 s; reference: 0.0011685 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 9.095936260462418,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0106286 s; reference: 0.0011685 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 40.23001185291551,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.047009 s; reference: 0.0011685 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 307.7443220195116,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.359601 s; reference: 0.0011685 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 59.136687476964006,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0691015 s; reference: 0.0011685 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 288.65657143214634,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.337297 s; reference: 0.0011685 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 1.9485179781060498,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00227685 s; reference: 0.0011685 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 18.746583882889336,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0219055 s; reference: 0.0011685 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 16.730137226699195,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0195492 s; reference: 0.0011685 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 19.261993744213573,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0225077 s; reference: 0.0011685 s"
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
        "date": 1796525303273,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.5983784029692398,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00144028 s; reference: 0.000901087 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.44348436943191155,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000399618 s; reference: 0.000901087 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.809806378279824,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00433405 s; reference: 0.000901087 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 9.05054894807134,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00815533 s; reference: 0.000901087 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 42.49032002447568,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0382875 s; reference: 0.000901087 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 327.20404799887007,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.294839 s; reference: 0.000901087 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 65.86924348018135,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0593539 s; reference: 0.000901087 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 308.1586539359745,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.277678 s; reference: 0.000901087 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 2.1371432503107033,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00192575 s; reference: 0.000901087 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 19.49144200277387,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0175635 s; reference: 0.000901087 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 17.877448015517086,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0161091 s; reference: 0.000901087 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 20.483549313160342,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0184575 s; reference: 0.000901087 s"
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
        "date": 1796525533397,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.575622790112496,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00127579 s; reference: 0.000809703 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.43584190746884716,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000352902 s; reference: 0.000809703 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.604205492714263,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00372804 s; reference: 0.000809703 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 9.0104458055734,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00729578 s; reference: 0.000809703 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 43.03266629930671,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0348437 s; reference: 0.000809703 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 343.0406729434029,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.277761 s; reference: 0.000809703 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 61.58967670962463,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0498693 s; reference: 0.000809703 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 286.17393044558673,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.231716 s; reference: 0.000809703 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 2.0536795590611385,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00166287 s; reference: 0.000809703 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 20.24210976154686,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0163901 s; reference: 0.000809703 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 18.31787087397638,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.014832 s; reference: 0.000809703 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 21.04087918687756,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0170369 s; reference: 0.000809703 s"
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
        "date": 1796525633139,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.4923078482218095,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00176718 s; reference: 0.00118419 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.41986954840722357,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000497207 s; reference: 0.00118419 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.514612048407288,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00534618 s; reference: 0.00118419 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 8.642789103885612,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0102347 s; reference: 0.00118419 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 38.827723329450485,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0459796 s; reference: 0.00118419 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 301.540224830653,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.357082 s; reference: 0.00118419 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 57.220587167804084,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0677603 s; reference: 0.00118419 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 288.5963169911055,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.341754 s; reference: 0.00118419 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 1.9141901580486183,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00226677 s; reference: 0.00118419 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 18.46810573284144,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0218698 s; reference: 0.00118419 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 16.87455096054367,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0199827 s; reference: 0.00118419 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 18.971534225128096,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.022466 s; reference: 0.00118419 s"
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
        "date": 1796526280090,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.4760177778716315,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00173988 s; reference: 0.00117877 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.42056458898547305,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000495748 s; reference: 0.00117877 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.414475185563048,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00520365 s; reference: 0.00117877 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 8.321222393874791,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0098088 s; reference: 0.00117877 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 39.03160245988319,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0460092 s; reference: 0.00117877 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 299.30121338468905,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.352807 s; reference: 0.00117877 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 57.67484384138209,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0679853 s; reference: 0.00117877 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 283.40746236137534,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.334072 s; reference: 0.00117877 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 1.9144357376166885,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00225668 s; reference: 0.00117877 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 17.69477395488005,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0208581 s; reference: 0.00117877 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 16.3353303319056,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0192556 s; reference: 0.00117877 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 19.130087404754654,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.02255 s; reference: 0.00117877 s"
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
        "date": 1796527609075,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.472567229986801,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00174754 s; reference: 0.00118673 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.42049466242227357,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000499013 s; reference: 0.00118673 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.589772639643545,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00544681 s; reference: 0.00118673 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 8.79242387790297,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0104342 s; reference: 0.00118673 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 38.458151969807034,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0456394 s; reference: 0.00118673 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 301.18131400682194,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.35742 s; reference: 0.00118673 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 57.572120329007966,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0683225 s; reference: 0.00118673 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 279.4240645601528,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.331601 s; reference: 0.00118673 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 1.9145288918076024,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00227203 s; reference: 0.00118673 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 17.798653188117417,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0211222 s; reference: 0.00118673 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 16.196283311629415,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0192206 s; reference: 0.00118673 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 18.692004953074637,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0221823 s; reference: 0.00118673 s"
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
        "date": 1796530285570,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.842722467050342,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00250617 s; reference: 0.00136004 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.5519170964636243,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000750629 s; reference: 0.00136004 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 5.571234931937952,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00757709 s; reference: 0.00136004 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 10.41160011277216,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0141602 s; reference: 0.00136004 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 53.229868860213166,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0723947 s; reference: 0.00136004 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 413.3279234364767,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.562142 s; reference: 0.00136004 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 66.49672196763508,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0904381 s; reference: 0.00136004 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 316.14536867815775,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.42997 s; reference: 0.00136004 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 3.064363986744685,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00416765 s; reference: 0.00136004 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 24.13197199927771,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0328204 s; reference: 0.00136004 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 21.75642307180263,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0295896 s; reference: 0.00136004 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 24.494718347987888,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0333138 s; reference: 0.00136004 s"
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
        "date": 1796558455815,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.7955289843840412,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00244169 s; reference: 0.00135987 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.5357949656955809,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000728612 s; reference: 0.00135987 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 5.558243067345646,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00755849 s; reference: 0.00135987 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 10.152497665203894,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0138061 s; reference: 0.00135987 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 51.78399773501546,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0704195 s; reference: 0.00135987 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 376.8126901831526,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.512416 s; reference: 0.00135987 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 65.34654194878173,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0888628 s; reference: 0.00135987 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 314.03725429597165,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.42705 s; reference: 0.00135987 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 3.0016332443509084,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00408183 s; reference: 0.00135987 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 23.46574672575652,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0319104 s; reference: 0.00135987 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 21.094189885774377,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0286854 s; reference: 0.00135987 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 24.130847801601842,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0328148 s; reference: 0.00135987 s"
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
        "date": 1796561719421,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.84807722056151,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00253827 s; reference: 0.00137347 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.5702406500088559,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000783207 s; reference: 0.00137347 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 5.7184389145338965,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00785409 s; reference: 0.00137347 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 10.640106882543895,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0146138 s; reference: 0.00137347 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 55.121798657979525,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.075708 s; reference: 0.00137347 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 372.29137710833476,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.51133 s; reference: 0.00137347 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 64.9311279648174,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0891808 s; reference: 0.00137347 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 311.5923318101046,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.427962 s; reference: 0.00137347 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 2.9624304906073045,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0040688 s; reference: 0.00137347 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 23.40610098114031,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0321475 s; reference: 0.00137347 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 21.166672672873663,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0290717 s; reference: 0.00137347 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 23.593198236796198,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0324045 s; reference: 0.00137347 s"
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
        "date": 1796562905289,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.5785225557210765,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00145044 s; reference: 0.000918857 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.44363704036109824,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000407639 s; reference: 0.000918857 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.65963583008958,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00428154 s; reference: 0.000918857 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 9.050716270145235,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00831631 s; reference: 0.000918857 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 41.440386261763486,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0380778 s; reference: 0.000918857 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 312.304566428651,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.286963 s; reference: 0.000918857 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 63.80047602506899,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0586235 s; reference: 0.000918857 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 302.117926940848,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.277603 s; reference: 0.000918857 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 2.1156986342500788,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00194402 s; reference: 0.000918857 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 18.908945570087702,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0173746 s; reference: 0.000918857 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 17.314379712763294,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0159094 s; reference: 0.000918857 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 19.90321997835705,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0182882 s; reference: 0.000918857 s"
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
        "date": 1796565150502,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.7921805409665785,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00245381 s; reference: 0.00136917 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.5386378940867917,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000737489 s; reference: 0.00136917 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 5.516183479965567,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00755262 s; reference: 0.00136917 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 10.23968173511584,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0140199 s; reference: 0.00136917 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 52.06052189128236,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0712799 s; reference: 0.00136917 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 374.57057174601556,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.512852 s; reference: 0.00136917 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 65.43044346442404,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0895857 s; reference: 0.00136917 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 311.92979854994365,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.427086 s; reference: 0.00136917 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 2.9708430046151637,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0040676 s; reference: 0.00136917 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 23.551433930226747,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.032246 s; reference: 0.00136917 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 21.59748724412128,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0295707 s; reference: 0.00136917 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 24.086674885720537,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0329788 s; reference: 0.00136917 s"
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
        "date": 1796565981327,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.5033523190303208,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00174335 s; reference: 0.00115964 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.4263046018413004,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000494362 s; reference: 0.00115964 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.4725118463088185,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00518653 s; reference: 0.00115964 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 9.099431291489488,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0105521 s; reference: 0.00115964 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 39.096251870259685,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0453378 s; reference: 0.00115964 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 302.8343501680906,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.35118 s; reference: 0.00115964 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 58.19458282502743,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0674851 s; reference: 0.00115964 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 287.23696131199296,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.333093 s; reference: 0.00115964 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 1.9529834561490445,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00226477 s; reference: 0.00115964 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 18.052632486704468,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0209346 s; reference: 0.00115964 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 16.675084185279047,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0193372 s; reference: 0.00115964 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 18.913660646177103,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0219331 s; reference: 0.00115964 s"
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
        "date": 1796568000800,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.4792743211493709,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00172964 s; reference: 0.00116925 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.4181885824219314,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000488967 s; reference: 0.00116925 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.505298695753625,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00526782 s; reference: 0.00116925 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 8.692533675457511,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0101637 s; reference: 0.00116925 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 39.25543724621967,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0458994 s; reference: 0.00116925 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 309.4383211469008,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.361811 s; reference: 0.00116925 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 58.09780286524053,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0679309 s; reference: 0.00116925 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 286.7395911917473,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.33527 s; reference: 0.00116925 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 1.9366700876657659,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00226445 s; reference: 0.00116925 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 18.35628052176038,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0214631 s; reference: 0.00116925 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 16.850001282919926,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0197019 s; reference: 0.00116925 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 19.391412443934875,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0226734 s; reference: 0.00116925 s"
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
        "date": 1796569722202,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.5972042696768765,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00145562 s; reference: 0.000911354 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.4549275034668961,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0004146 s; reference: 0.000911354 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.804482122176601,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00437858 s; reference: 0.000911354 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 9.108667981836726,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00830122 s; reference: 0.000911354 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 43.018964090330265,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0392055 s; reference: 0.000911354 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 324.8963882275282,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.296096 s; reference: 0.000911354 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 64.81792585466623,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0590721 s; reference: 0.000911354 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 306.43628600621565,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.279272 s; reference: 0.000911354 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 2.1661593628673605,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00197414 s; reference: 0.000911354 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 19.42555472385987,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0177036 s; reference: 0.000911354 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 17.57641048353354,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0160183 s; reference: 0.000911354 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 20.445503064442626,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0186331 s; reference: 0.000911354 s"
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
        "date": 1796570634987,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.5641094577074428,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00116646 s; reference: 0.000745767 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.41295443955102024,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000307968 s; reference: 0.000745767 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.648195986017704,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00346647 s; reference: 0.000745767 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 9.378015266157025,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00699382 s; reference: 0.000745767 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 42.44726808289238,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0316558 s; reference: 0.000745767 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 346.313452919409,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.258269 s; reference: 0.000745767 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 63.94328527324882,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0476868 s; reference: 0.000745767 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 296.432810493979,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.22107 s; reference: 0.000745767 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 2.0593442326180833,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00153579 s; reference: 0.000745767 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 22.922688371379195,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.017095 s; reference: 0.000745767 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 19.92966574703909,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0148629 s; reference: 0.000745767 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 23.501561813835494,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0175267 s; reference: 0.000745767 s"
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
        "date": 1796571158500,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.5186666720786943,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00112643 s; reference: 0.000741723 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.4044286074513867,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000299974 s; reference: 0.000741723 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.462733392445594,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00331011 s; reference: 0.000741723 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 8.744519180465721,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00648601 s; reference: 0.000741723 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 41.49680406351969,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0307791 s; reference: 0.000741723 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 325.82716594091556,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.241674 s; reference: 0.000741723 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 60.56736814226353,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0449242 s; reference: 0.000741723 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 276.91799364819275,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.205396 s; reference: 0.000741723 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 1.955657300655129,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00145056 s; reference: 0.000741723 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 19.06766272609151,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0141429 s; reference: 0.000741723 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 17.75884528344005,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0131721 s; reference: 0.000741723 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 20.42621032407619,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0151506 s; reference: 0.000741723 s"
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
        "date": 1796571208460,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.8054221546651055,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00246842 s; reference: 0.00136722 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.5441910030837285,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000744031 s; reference: 0.00136722 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 5.500060706927166,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00751982 s; reference: 0.00136722 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 10.660122993699039,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0145748 s; reference: 0.00136722 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 52.36366389097683,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0715929 s; reference: 0.00136722 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 377.67787136391195,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.51637 s; reference: 0.00136722 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 65.90756525601324,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0901104 s; reference: 0.00136722 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 316.08623239354637,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.432161 s; reference: 0.00136722 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 2.998338238637235,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0040994 s; reference: 0.00136722 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 24.025888223033117,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0328488 s; reference: 0.00136722 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 21.59714209219924,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0295281 s; reference: 0.00136722 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 24.813231774638464,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0339252 s; reference: 0.00136722 s"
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
        "date": 1796573583825,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.8274360601846746,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00249044 s; reference: 0.0013628 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.5364655985288667,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000731098 s; reference: 0.0013628 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 5.631994305861461,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00767531 s; reference: 0.0013628 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 10.696837772102702,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0145777 s; reference: 0.0013628 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 53.19401528466974,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0724931 s; reference: 0.0013628 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 388.0306280063853,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.52881 s; reference: 0.0013628 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 67.36507937675601,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0918055 s; reference: 0.0013628 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 323.2362993973397,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.440508 s; reference: 0.0013628 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 2.9843352497208295,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00406707 s; reference: 0.0013628 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 23.781434614649637,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0324095 s; reference: 0.0013628 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 21.715737761465142,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0295943 s; reference: 0.0013628 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 24.74070538338793,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0337168 s; reference: 0.0013628 s"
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
        "date": 1796577465539,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.7913012290474355,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00244477 s; reference: 0.0013648 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.5422793929105993,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000740104 s; reference: 0.0013648 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 5.524991903601518,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00754052 s; reference: 0.0013648 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 10.553267800036544,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0144031 s; reference: 0.0013648 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 53.523588769740996,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0730491 s; reference: 0.0013648 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 379.4575476888859,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.517884 s; reference: 0.0013648 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 65.84702909297582,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0898682 s; reference: 0.0013648 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 319.26208050746396,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.43573 s; reference: 0.0013648 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 2.953267946565984,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00403063 s; reference: 0.0013648 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 23.588341752176067,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0321934 s; reference: 0.0013648 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 21.326686215326404,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0291067 s; reference: 0.0013648 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 24.325401779934108,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0331994 s; reference: 0.0013648 s"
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
        "date": 1796578004838,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.822827232556738,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00195262 s; reference: 0.0010712 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.5074229627901358,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000543553 s; reference: 0.0010712 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 5.247134296799101,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00562075 s; reference: 0.0010712 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 10.38908591574997,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0111288 s; reference: 0.0010712 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 46.63405442375551,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0499545 s; reference: 0.0010712 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 357.36366870408966,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.382809 s; reference: 0.0010712 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 67.23193923213863,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0720191 s; reference: 0.0010712 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 308.68015493409627,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.330659 s; reference: 0.0010712 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 2.55975851452792,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00274202 s; reference: 0.0010712 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 22.454015719187428,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0240528 s; reference: 0.0010712 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 21.99427559518393,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0235603 s; reference: 0.0010712 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 24.46203660787887,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0262038 s; reference: 0.0010712 s"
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
        "date": 1796657129401,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.6475402384453257,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00144984 s; reference: 0.000880004 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.4611354039478717,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000405801 s; reference: 0.000880004 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.804000890916354,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00422754 s; reference: 0.000880004 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 9.496006836373564,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00835652 s; reference: 0.000880004 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 42.19312639509931,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0371301 s; reference: 0.000880004 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 317.6302744095154,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.279516 s; reference: 0.000880004 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 65.14415957232369,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0573271 s; reference: 0.000880004 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 309.6940434377896,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.272532 s; reference: 0.000880004 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 2.1366107426864107,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00188023 s; reference: 0.000880004 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 19.591533674944124,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0172406 s; reference: 0.000880004 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 17.945460475257,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0157921 s; reference: 0.000880004 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 20.480838723570443,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0180232 s; reference: 0.000880004 s"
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
        "date": 1796658617910,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.4513512279948388,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00176482 s; reference: 0.00121599 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.4026755231233821,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000489648 s; reference: 0.00121599 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.399594485629032,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00534985 s; reference: 0.00121599 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 8.38006671948867,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.01019 s; reference: 0.00121599 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 38.21431981357595,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0464681 s; reference: 0.00121599 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 306.22183058773146,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.372362 s; reference: 0.00121599 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 56.73609616553802,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0689903 s; reference: 0.00121599 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 279.50226256621494,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.339871 s; reference: 0.00121599 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 1.8681301149299454,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00227162 s; reference: 0.00121599 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 17.823142773376343,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0216727 s; reference: 0.00121599 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 16.613982145360016,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0202024 s; reference: 0.00121599 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 18.92619860499652,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.023014 s; reference: 0.00121599 s"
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
        "date": 1796670204457,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.8558259257876566,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00257713 s; reference: 0.00138867 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.5448385219842509,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000756602 s; reference: 0.00138867 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 5.4983307793652285,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00763538 s; reference: 0.00138867 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 10.596035636997149,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0147144 s; reference: 0.00138867 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 52.39082447151738,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0727537 s; reference: 0.00138867 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 387.77370610465863,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.53849 s; reference: 0.00138867 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 65.3437795250716,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0907411 s; reference: 0.00138867 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 313.89785349100146,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.435901 s; reference: 0.00138867 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 2.9476240609962656,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00409328 s; reference: 0.00138867 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 23.907316486714574,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0331994 s; reference: 0.00138867 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 21.715973966654406,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0301564 s; reference: 0.00138867 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 24.511212871169942,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.034038 s; reference: 0.00138867 s"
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
        "date": 1796751721904,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.4901658590225528,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00178972 s; reference: 0.00120102 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.41165675842456034,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000494408 s; reference: 0.00120102 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.4552796789546045,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00535088 s; reference: 0.00120102 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 8.790347371432322,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0105574 s; reference: 0.00120102 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 38.9623836406899,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0467946 s; reference: 0.00120102 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 311.33004945890775,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.373914 s; reference: 0.00120102 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 56.92467735775414,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0683677 s; reference: 0.00120102 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 281.63706932526867,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.338252 s; reference: 0.00120102 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 1.9688210854147672,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00236459 s; reference: 0.00120102 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 18.238595527188497,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0219049 s; reference: 0.00120102 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 16.712943997650758,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0200726 s; reference: 0.00120102 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 19.19413748319676,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0230525 s; reference: 0.00120102 s"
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
        "date": 1796753456385,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.7704224844781329,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00245731 s; reference: 0.00138798 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.5389371604770044,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000748034 s; reference: 0.00138798 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 5.480435597063828,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00760673 s; reference: 0.00138798 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 10.663637804601729,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0148009 s; reference: 0.00138798 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 52.22955374008148,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0724936 s; reference: 0.00138798 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 377.3637480375433,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.523773 s; reference: 0.00138798 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 65.10651234182004,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0903665 s; reference: 0.00138798 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 313.25516434022836,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.434792 s; reference: 0.00138798 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 2.9155420106964325,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00404671 s; reference: 0.00138798 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 24.260926670463583,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0336737 s; reference: 0.00138798 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 21.539258490802602,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0298961 s; reference: 0.00138798 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 24.668082393172913,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0342388 s; reference: 0.00138798 s"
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
        "date": 1796759086232,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.6141616414743638,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0014282 s; reference: 0.000884791 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.4534271633408108,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000401188 s; reference: 0.000884791 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.772549239003657,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00422271 s; reference: 0.000884791 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 9.435188968253357,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00834817 s; reference: 0.000884791 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 42.054560876833,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0372095 s; reference: 0.000884791 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 318.92665899290853,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.282184 s; reference: 0.000884791 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 64.86628883760466,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0573931 s; reference: 0.000884791 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 301.58054863807354,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.266836 s; reference: 0.000884791 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 2.1332121748458595,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00188745 s; reference: 0.000884791 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 19.256213469521736,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0170377 s; reference: 0.000884791 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 17.764086793347964,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0157175 s; reference: 0.000884791 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 20.29398225460425,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0179559 s; reference: 0.000884791 s"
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
        "date": 1796761907492,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.58307271685951,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00122347 s; reference: 0.000772847 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.41918258076819115,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000323964 s; reference: 0.000772847 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.5848673800023505,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0035434 s; reference: 0.000772847 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 8.99060486753978,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00694836 s; reference: 0.000772847 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 43.644064090694876,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0337302 s; reference: 0.000772847 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 320.38667679653173,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.24761 s; reference: 0.000772847 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 62.35634220023906,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0481919 s; reference: 0.000772847 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 284.18850950047374,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.219634 s; reference: 0.000772847 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 1.9681088236319788,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00152105 s; reference: 0.000772847 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 18.528160166400664,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0143194 s; reference: 0.000772847 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 17.366966553694986,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.013422 s; reference: 0.000772847 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 19.97444643006778,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0154372 s; reference: 0.000772847 s"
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
        "date": 1796762043222,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.7714287494018175,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00241728 s; reference: 0.00136459 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.5395180390940434,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000736222 s; reference: 0.00136459 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 5.491807807780079,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00749408 s; reference: 0.00136459 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 10.5272674909804,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0143654 s; reference: 0.00136459 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 52.82707285422674,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0720874 s; reference: 0.00136459 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 375.54386439467686,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.512464 s; reference: 0.00136459 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 65.75763598230056,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0897323 s; reference: 0.00136459 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 313.73046962149084,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.428114 s; reference: 0.00136459 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 2.9592955257042632,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00403823 s; reference: 0.00136459 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 23.734937622479283,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0323885 s; reference: 0.00136459 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 21.395112238766178,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0291956 s; reference: 0.00136459 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 24.40506686257201,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.033303 s; reference: 0.00136459 s"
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
        "date": 1796777014077,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.8688384874369204,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00277607 s; reference: 0.00148545 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.562198955065478,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000835119 s; reference: 0.00148545 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.5407118780735205,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.006745 s; reference: 0.00148545 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 9.348729106509674,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0138871 s; reference: 0.00148545 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 39.97341750079705,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0593786 s; reference: 0.00148545 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 302.83423889431987,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.449845 s; reference: 0.00148545 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 58.202350666537306,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0864567 s; reference: 0.00148545 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 281.24054310766525,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.417769 s; reference: 0.00148545 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 1.9986064838215858,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00296883 s; reference: 0.00148545 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 18.19335272586061,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0270253 s; reference: 0.00148545 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 16.811227701210502,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0249723 s; reference: 0.00148545 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 19.474259332682735,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0289281 s; reference: 0.00148545 s"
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
        "date": 1796788594371,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.6756516834632178,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0018895 s; reference: 0.00112762 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.49626469247533883,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000559597 s; reference: 0.00112762 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 5.029895762578764,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0056718 s; reference: 0.00112762 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 9.894152097620827,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0111568 s; reference: 0.00112762 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 45.06005313863256,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0508105 s; reference: 0.00112762 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 344.3711744585738,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.388319 s; reference: 0.00112762 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 68.44769505287181,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0771829 s; reference: 0.00112762 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 311.6270190796628,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.351396 s; reference: 0.00112762 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 2.2504917445491506,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0025377 s; reference: 0.00112762 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 20.675091209998776,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0233136 s; reference: 0.00112762 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 19.249791152705996,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0217064 s; reference: 0.00112762 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 21.712983474936017,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.024484 s; reference: 0.00112762 s"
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
        "date": 1796815720794,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.8410932870199743,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00253233 s; reference: 0.00137545 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.5635325495645351,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00077511 s; reference: 0.00137545 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 5.78827051684952,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00796147 s; reference: 0.00137545 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 10.922064330302137,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0150227 s; reference: 0.00137545 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 56.20689324248589,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0773097 s; reference: 0.00137545 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 401.73209974804263,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.552562 s; reference: 0.00137545 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 68.56065058055486,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0943016 s; reference: 0.00137545 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 328.20347399429977,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.451427 s; reference: 0.00137545 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 2.997249987911503,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00412256 s; reference: 0.00137545 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 24.859915874723495,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0341935 s; reference: 0.00137545 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 22.558048520181988,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0310274 s; reference: 0.00137545 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 27.8555925576408,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0383139 s; reference: 0.00137545 s"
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
        "date": 1796825979296,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.5804017482297175,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00125874 s; reference: 0.000796469 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.4178819263530073,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00033283 s; reference: 0.000796469 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.825152014746811,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00384308 s; reference: 0.000796469 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 9.622702201918095,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00766418 s; reference: 0.000796469 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 43.269738056693726,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.034463 s; reference: 0.000796469 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 350.39059900911207,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.279075 s; reference: 0.000796469 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 62.31495764479668,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0496319 s; reference: 0.000796469 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 286.03687400487297,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.22782 s; reference: 0.000796469 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 1.9496891906817326,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00155287 s; reference: 0.000796469 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 20.178458923230465,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0160715 s; reference: 0.000796469 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 18.5323684915761,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0147605 s; reference: 0.000796469 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 21.49949841127796,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0171237 s; reference: 0.000796469 s"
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
        "date": 1797113927094,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.7988238005898227,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00244222 s; reference: 0.00135768 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.5471632448756657,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000742871 s; reference: 0.00135768 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 5.558293645313604,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00754637 s; reference: 0.00135768 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 10.628687361489979,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0144303 s; reference: 0.00135768 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 52.89261297471289,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0718111 s; reference: 0.00135768 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 400.67991304753644,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.543994 s; reference: 0.00135768 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 68.09280477238099,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0924481 s; reference: 0.00135768 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 319.32139946972563,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.433536 s; reference: 0.00135768 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 2.9558312058240763,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00401307 s; reference: 0.00135768 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 23.75252453024973,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0322483 s; reference: 0.00135768 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 21.362703821675268,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0290037 s; reference: 0.00135768 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 24.209497391253535,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0328687 s; reference: 0.00135768 s"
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
        "date": 1797158510457,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.4881845308355657,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00174233 s; reference: 0.00117077 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.42752255024509955,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000500533 s; reference: 0.00117077 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.496084429575996,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0052639 s; reference: 0.00117077 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 8.865112794993506,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.010379 s; reference: 0.00117077 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 39.16349305522725,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0458516 s; reference: 0.00117077 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 297.59729649042697,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.348419 s; reference: 0.00117077 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 58.15573024522059,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0680872 s; reference: 0.00117077 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 284.13340656115315,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.332656 s; reference: 0.00117077 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 1.971753313723142,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00230848 s; reference: 0.00117077 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 17.970589554176943,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0210395 s; reference: 0.00117077 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 16.553719781218714,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0193807 s; reference: 0.00117077 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 19.03072794974106,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0222807 s; reference: 0.00117077 s"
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
        "date": 1797161791833,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.797967238329574,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00244085 s; reference: 0.00135756 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.537716877758462,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000729984 s; reference: 0.00135756 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 5.487874586948935,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00745013 s; reference: 0.00135756 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 10.555315337353687,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0143295 s; reference: 0.00135756 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 51.821792301234375,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0703513 s; reference: 0.00135756 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 374.368749272862,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.508229 s; reference: 0.00135756 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 65.66812860117497,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0891486 s; reference: 0.00135756 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 313.2882549749538,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.425308 s; reference: 0.00135756 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 2.9454566347627473,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00399864 s; reference: 0.00135756 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 23.20891126889368,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0315075 s; reference: 0.00135756 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 21.008218409192917,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.02852 s; reference: 0.00135756 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 23.77000092815042,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0322692 s; reference: 0.00135756 s"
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
        "date": 1797180848883,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.7743461340431979,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00243561 s; reference: 0.00137268 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.539661407377036,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000740784 s; reference: 0.00137268 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 5.505235735543519,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00755694 s; reference: 0.00137268 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 11.078297813990135,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.015207 s; reference: 0.00137268 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 51.800357256412305,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0711054 s; reference: 0.00137268 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 371.31721840618206,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.5097 s; reference: 0.00137268 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 65.36287719904668,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0897224 s; reference: 0.00137268 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 312.52628867925046,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.428999 s; reference: 0.00137268 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 2.935721456221464,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00402981 s; reference: 0.00137268 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 23.712979408021905,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0325504 s; reference: 0.00137268 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 21.09724976345055,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0289598 s; reference: 0.00137268 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 23.856873623862395,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0327479 s; reference: 0.00137268 s"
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
        "date": 1797181707337,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.6604470183193876,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.001593 s; reference: 0.000959379 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.4878650668479033,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000468047 s; reference: 0.000959379 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.931977873220215,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00473164 s; reference: 0.000959379 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 11.037694175150152,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0105893 s; reference: 0.000959379 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 47.273769803509474,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0453535 s; reference: 0.000959379 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 349.2020682150942,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.335017 s; reference: 0.000959379 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 68.1048303125319,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0653383 s; reference: 0.000959379 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 308.58070793902033,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.296046 s; reference: 0.000959379 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 2.3103153185994456,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00221647 s; reference: 0.000959379 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 18.327083457221228,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0175826 s; reference: 0.000959379 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 22.109825210004985,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0212117 s; reference: 0.000959379 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 22.926401349348442,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0219951 s; reference: 0.000959379 s"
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
        "date": 1797200401714,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.8083403781150171,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00247708 s; reference: 0.00136981 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.5457980911125558,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000747637 s; reference: 0.00136981 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 5.523632543557619,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0075663 s; reference: 0.00136981 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 11.399615711948204,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0156153 s; reference: 0.00136981 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 53.25536681810555,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0729495 s; reference: 0.00136981 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 371.6299052548412,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.509061 s; reference: 0.00136981 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 66.27881831410002,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0907891 s; reference: 0.00136981 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 315.0838768394101,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.431604 s; reference: 0.00136981 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 3.0090071148640014,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00412176 s; reference: 0.00136981 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 20.284841795012944,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0277863 s; reference: 0.00136981 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 21.37363685065943,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0292777 s; reference: 0.00136981 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 25.203608394059746,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0345241 s; reference: 0.00136981 s"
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
        "date": 1797202355870,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.5675433067732172,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00114032 s; reference: 0.000727455 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.42465827807026796,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00030892 s; reference: 0.000727455 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.616678958381891,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00335843 s; reference: 0.000727455 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 9.43842063193175,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00686603 s; reference: 0.000727455 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 41.719930635044264,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0303494 s; reference: 0.000727455 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 311.5019585398697,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.226604 s; reference: 0.000727455 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 61.23526731204248,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0445459 s; reference: 0.000727455 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 286.67640838586516,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.208544 s; reference: 0.000727455 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 2.024845506018385,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00147298 s; reference: 0.000727455 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 16.595347756704406,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0120724 s; reference: 0.000727455 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 17.825688306759794,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0129674 s; reference: 0.000727455 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 20.85937077943907,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0151743 s; reference: 0.000727455 s"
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
        "date": 1797209643933,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.2921153602689928,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00219399 s; reference: 0.00169798 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.3838473249195893,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000651767 s; reference: 0.00169798 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 3.8950721001833943,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00661377 s; reference: 0.00169798 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 8.417268703824224,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0142924 s; reference: 0.00169798 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 35.83090957827657,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0608403 s; reference: 0.00169798 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 268.7191547640029,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.456281 s; reference: 0.00169798 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 58.997459341767886,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.100177 s; reference: 0.00169798 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 272.348092593261,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.462443 s; reference: 0.00169798 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 2.3238085142255067,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00394579 s; reference: 0.00169798 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 13.975063384010388,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0237294 s; reference: 0.00169798 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 14.957337667943142,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0253973 s; reference: 0.00169798 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 17.316925061249595,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0294039 s; reference: 0.00169798 s"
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
        "date": 1797216736173,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.6130434686302526,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00145887 s; reference: 0.000904422 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.44760078812518267,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00040482 s; reference: 0.000904422 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.694334060850426,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00424566 s; reference: 0.000904422 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 9.502179292358502,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00859398 s; reference: 0.000904422 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 42.233525942302045,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0381969 s; reference: 0.000904422 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 313.59693594190134,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.283624 s; reference: 0.000904422 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 64.49607705216252,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0583317 s; reference: 0.000904422 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 299.80999688034905,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.271155 s; reference: 0.000904422 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 2.1100183321353545,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00190835 s; reference: 0.000904422 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 16.2037356454422,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.014655 s; reference: 0.000904422 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 17.505632326402786,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0158325 s; reference: 0.000904422 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 20.022104725345137,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0181084 s; reference: 0.000904422 s"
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
        "date": 1797217306493,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.7312967943397413,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00160802 s; reference: 0.000928798 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.5177966576172314,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000480929 s; reference: 0.000928798 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 5.146074280933577,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00477966 s; reference: 0.000928798 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 10.28517180265447,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00955285 s; reference: 0.000928798 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 47.035880783351836,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0436868 s; reference: 0.000928798 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 343.256160110878,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.318816 s; reference: 0.000928798 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 66.90811134362767,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0621441 s; reference: 0.000928798 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 307.9384828550455,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.286013 s; reference: 0.000928798 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 2.2674984226848705,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00210605 s; reference: 0.000928798 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 18.495317603965503,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0171784 s; reference: 0.000928798 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 19.45299085476721,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0180679 s; reference: 0.000928798 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 22.400158053648553,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0208052 s; reference: 0.000928798 s"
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
        "date": 1797245266799,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.8387776859040923,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00249748 s; reference: 0.00135823 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.5628146105137627,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00076443 s; reference: 0.00135823 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 5.591738347109624,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00759485 s; reference: 0.00135823 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 11.258790319995587,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.015292 s; reference: 0.00135823 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 53.311116624667584,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0724086 s; reference: 0.00135823 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 369.2511973318182,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.501527 s; reference: 0.00135823 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 68.20877658867104,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.092643 s; reference: 0.00135823 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 320.7622775858623,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.435668 s; reference: 0.00135823 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 3.0434699059798764,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00413372 s; reference: 0.00135823 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 20.369792383681695,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0276668 s; reference: 0.00135823 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 21.7896286849744,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0295953 s; reference: 0.00135823 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 24.296515972585816,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0330002 s; reference: 0.00135823 s"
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
        "date": 1797248794603,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.807897509409444,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00246757 s; reference: 0.00136489 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.5363678724972473,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000732081 s; reference: 0.00136489 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 5.643285226726717,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00770244 s; reference: 0.00136489 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 11.002360636673565,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.015017 s; reference: 0.00136489 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 51.907332919941474,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0708476 s; reference: 0.00136489 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 362.4213348208804,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.494664 s; reference: 0.00136489 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 65.912960496122,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0899637 s; reference: 0.00136489 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 315.6736899627986,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.430859 s; reference: 0.00136489 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 2.944376306885561,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00401874 s; reference: 0.00136489 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 9.187937307571064,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0125405 s; reference: 0.00136489 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 9.030524160930357,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0123256 s; reference: 0.00136489 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 11.840440886586753,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0161609 s; reference: 0.00136489 s"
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
        "date": 1797253909157,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.5401240020757634,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00121171 s; reference: 0.000786761 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.40750049887241774,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000320605 s; reference: 0.000786761 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.467140592883899,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00351457 s; reference: 0.000786761 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 9.082975643167599,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00714613 s; reference: 0.000786761 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 39.97260031950614,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0314489 s; reference: 0.000786761 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 302.7779033275024,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.238214 s; reference: 0.000786761 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 59.74482212510904,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0470049 s; reference: 0.000786761 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 276.610297154848,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.217626 s; reference: 0.000786761 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 1.9660614849937714,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00154682 s; reference: 0.000786761 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 5.792427433483861,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00455726 s; reference: 0.000786761 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 7.157741042064488,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00563143 s; reference: 0.000786761 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 10.024918622053747,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00788722 s; reference: 0.000786761 s"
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
        "date": 1797276666151,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.757904924059126,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00239949 s; reference: 0.00136497 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.5376359368555443,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000733858 s; reference: 0.00136497 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 5.458593289835306,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00745083 s; reference: 0.00136497 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 10.931272582902048,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0149209 s; reference: 0.00136497 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 52.051762966661464,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0710492 s; reference: 0.00136497 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 367.4693143895342,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.501585 s; reference: 0.00136497 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 65.32873421591177,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0891719 s; reference: 0.00136497 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 318.23718435307757,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.434385 s; reference: 0.00136497 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 2.925343523537104,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00399301 s; reference: 0.00136497 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 7.74039760523924,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0105654 s; reference: 0.00136497 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 9.016431838908836,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0123072 s; reference: 0.00136497 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 11.909324879946238,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0162559 s; reference: 0.00136497 s"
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
        "date": 1797283788064,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.528270240979737,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00123603 s; reference: 0.000808775 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.4123219760082015,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000333475 s; reference: 0.000808775 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.554293563873197,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0036834 s; reference: 0.000808775 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 9.235017919038693,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00746905 s; reference: 0.000808775 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 42.177661387667264,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0341122 s; reference: 0.000808775 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 333.8714499526097,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.270027 s; reference: 0.000808775 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 62.984216243143585,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.05094 s; reference: 0.000808775 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 286.1135965584175,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.231401 s; reference: 0.000808775 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 1.9375901441489634,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00156707 s; reference: 0.000808775 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 6.227680274319965,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00503679 s; reference: 0.000808775 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 7.624672884626385,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00616664 s; reference: 0.000808775 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 10.863502743858739,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00878612 s; reference: 0.000808775 s"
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
        "date": 1797302070269,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.816170288794481,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00247997 s; reference: 0.00136549 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.5487293224715549,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000749286 s; reference: 0.00136549 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 5.573027157956631,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00760992 s; reference: 0.00136549 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 10.673180802189751,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0145741 s; reference: 0.00136549 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 52.91949861275657,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0722612 s; reference: 0.00136549 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 374.50094910707475,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.511378 s; reference: 0.00136549 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 68.00549399019654,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.092861 s; reference: 0.00136549 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 317.64047683794956,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.433736 s; reference: 0.00136549 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 2.9828464758373365,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00407305 s; reference: 0.00136549 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 8.070746661249984,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0110205 s; reference: 0.00136549 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 9.510172157695175,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0129861 s; reference: 0.00136549 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 12.308087487833468,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0168066 s; reference: 0.00136549 s"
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
        "date": 1797303163602,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.8259411637071883,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00249069 s; reference: 0.00136406 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.544855563115939,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000743214 s; reference: 0.00136406 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 5.517669362546395,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00752641 s; reference: 0.00136406 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 10.704787779973056,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0146019 s; reference: 0.00136406 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 52.686711542641,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0718676 s; reference: 0.00136406 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 367.57014961265327,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.501386 s; reference: 0.00136406 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 68.13340727947455,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0929378 s; reference: 0.00136406 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 318.2177102699836,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.434067 s; reference: 0.00136406 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 2.9563130106112325,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00403258 s; reference: 0.00136406 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 7.773879518147129,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.010604 s; reference: 0.00136406 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 9.039748368101476,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0123307 s; reference: 0.00136406 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 11.884811913884809,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0162115 s; reference: 0.00136406 s"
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
        "date": 1797332146109,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.256081925521751,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0024081 s; reference: 0.00191716 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.351404371892362,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000673697 s; reference: 0.00191716 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 3.6506794439413977,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00699892 s; reference: 0.00191716 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 8.057232171020948,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.015447 s; reference: 0.00191716 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 33.4636962252019,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0641551 s; reference: 0.00191716 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 249.0041066049787,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.47738 s; reference: 0.00191716 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 54.641928460966646,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.104757 s; reference: 0.00191716 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 249.34762325152192,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.478038 s; reference: 0.00191716 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 2.027586174526157,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0038872 s; reference: 0.00191716 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 4.905199681224041,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00940403 s; reference: 0.00191716 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 5.979400737372212,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0114634 s; reference: 0.00191716 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 8.20597280559436,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0157321 s; reference: 0.00191716 s"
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
        "date": 1797334279992,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.7477152969301535,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0023952 s; reference: 0.00137047 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.5315075410090432,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000728417 s; reference: 0.00137047 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 5.4082410203146996,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00741185 s; reference: 0.00137047 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 10.764271618466712,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0147521 s; reference: 0.00137047 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 50.84758005156115,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0696853 s; reference: 0.00137047 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 352.9126436949089,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.483657 s; reference: 0.00137047 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 66.51658204248848,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0911592 s; reference: 0.00137047 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 320.15171690585095,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.438759 s; reference: 0.00137047 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 2.899629215718569,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00397386 s; reference: 0.00137047 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 7.561342849751254,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0103626 s; reference: 0.00137047 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 8.936057501267506,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0122466 s; reference: 0.00137047 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 11.712455585602338,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0160516 s; reference: 0.00137047 s"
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
        "date": 1797453304050,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.4677673117515124,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00171468 s; reference: 0.00116822 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.41796735900133447,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00048828 s; reference: 0.00116822 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.48332383174238,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00523753 s; reference: 0.00116822 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 9.078932636232906,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0106062 s; reference: 0.00116822 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 38.29906935666235,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0447419 s; reference: 0.00116822 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 288.4862894452199,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.337017 s; reference: 0.00116822 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 59.34537212056393,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0693287 s; reference: 0.00116822 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 286.71207662301293,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.334944 s; reference: 0.00116822 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 1.9274287294277788,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00225167 s; reference: 0.00116822 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 5.741295333790349,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00670712 s; reference: 0.00116822 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 7.195890514165577,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00840641 s; reference: 0.00116822 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 9.649097262192129,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0112723 s; reference: 0.00116822 s"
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
        "date": 1797506507065,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.589266215706272,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00143219 s; reference: 0.000901164 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.45899802921535326,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000413632 s; reference: 0.000901164 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.716293593632994,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00425015 s; reference: 0.000901164 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 9.309114656182224,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00838904 s; reference: 0.000901164 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 41.54846287697294,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.037442 s; reference: 0.000901164 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 305.33166327165736,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.275154 s; reference: 0.000901164 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 65.58950757031795,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0591069 s; reference: 0.000901164 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 303.3322225483094,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.273352 s; reference: 0.000901164 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 2.1340421943147234,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00192312 s; reference: 0.000901164 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 6.029847508357082,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00543388 s; reference: 0.000901164 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 7.354863265755018,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00662794 s; reference: 0.000901164 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 9.912692917166776,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00893296 s; reference: 0.000901164 s"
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
        "date": 1797513290711,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.7690360972849324,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00241092 s; reference: 0.00136284 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.5343747821680016,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00072827 s; reference: 0.00136284 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 5.460919620354546,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00744239 s; reference: 0.00136284 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 10.618901635923702,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0144719 s; reference: 0.00136284 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 51.671152625600776,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0704198 s; reference: 0.00136284 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 358.9526923460115,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.489197 s; reference: 0.00136284 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 67.12667544736141,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0914833 s; reference: 0.00136284 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 315.7113332772706,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.430266 s; reference: 0.00136284 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 2.9219001427164444,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0039821 s; reference: 0.00136284 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 7.653872597402351,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.010431 s; reference: 0.00136284 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 8.916105646646713,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0121513 s; reference: 0.00136284 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 11.747618401218448,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0160102 s; reference: 0.00136284 s"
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
        "date": 1797521322155,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.8024206347269898,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00247016 s; reference: 0.00137047 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.5453009813544646,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000747317 s; reference: 0.00137047 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 5.541868574909015,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00759495 s; reference: 0.00137047 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 11.284773730708858,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0154654 s; reference: 0.00137047 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 51.96668799914878,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0712186 s; reference: 0.00137047 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 363.1136532401536,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.497635 s; reference: 0.00137047 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 68.15773674438077,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0934079 s; reference: 0.00137047 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 319.3714171981479,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.437688 s; reference: 0.00137047 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 2.965960508433022,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00406475 s; reference: 0.00137047 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 7.88027365871816,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0107997 s; reference: 0.00137047 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 9.133066319956251,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0125166 s; reference: 0.00137047 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 12.02372257087662,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0164781 s; reference: 0.00137047 s"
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
        "date": 1797550822348,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.7568697870121333,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00247139 s; reference: 0.0014067 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.5348453084943371,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000752368 s; reference: 0.0014067 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 5.432917254029987,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0076425 s; reference: 0.0014067 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 10.442312272025438,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0146892 s; reference: 0.0014067 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 51.06218938892531,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0718293 s; reference: 0.0014067 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 362.6681566753959,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.510166 s; reference: 0.0014067 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 66.18680986672926,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0931052 s; reference: 0.0014067 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 308.6955547829123,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.434243 s; reference: 0.0014067 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 2.914982053780386,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00410051 s; reference: 0.0014067 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 7.667652660151278,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0107861 s; reference: 0.0014067 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 8.899460653739464,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0125189 s; reference: 0.0014067 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 11.878334659126255,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0167093 s; reference: 0.0014067 s"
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
        "date": 1797647936448,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.7944607352448565,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00245271 s; reference: 0.00136682 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.5436065652892911,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000743014 s; reference: 0.00136682 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 5.637402474638813,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00770534 s; reference: 0.00136682 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 11.077634721055917,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0151412 s; reference: 0.00136682 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 52.31109052805408,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0715001 s; reference: 0.00136682 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 367.182706770902,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.501874 s; reference: 0.00136682 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 69.65679487621944,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0952086 s; reference: 0.00136682 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 322.3221248672068,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.440558 s; reference: 0.00136682 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 3.01984381309903,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00412759 s; reference: 0.00136682 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 7.821178147290347,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0106902 s; reference: 0.00136682 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 9.142807706026321,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0124966 s; reference: 0.00136682 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 12.261973011882539,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.01676 s; reference: 0.00136682 s"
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
        "date": 1797649458373,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.7161836511261996,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00191608 s; reference: 0.00111648 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.5024624364742912,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000560987 s; reference: 0.00111648 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 5.10932573077354,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00570444 s; reference: 0.00111648 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 11.005643204765539,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0122875 s; reference: 0.00111648 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 45.63160588785272,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0509466 s; reference: 0.00111648 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 337.86228089719344,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.377215 s; reference: 0.00111648 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 69.89460941969122,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0780356 s; reference: 0.00111648 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 317.5334720699896,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.354518 s; reference: 0.00111648 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 2.318959529317949,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00258906 s; reference: 0.00111648 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 6.554109785584026,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0073175 s; reference: 0.00111648 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 7.93901075295015,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00886371 s; reference: 0.00111648 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 10.997370743783716,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0122783 s; reference: 0.00111648 s"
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
        "date": 1797733222319,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.5792442869708512,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0012026 s; reference: 0.000761506 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.4338081380873188,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000330348 s; reference: 0.000761506 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.665741307339272,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00355299 s; reference: 0.000761506 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 9.387717233964322,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0071488 s; reference: 0.000761506 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 41.947201991654374,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.031943 s; reference: 0.000761506 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 336.8759642062293,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.256533 s; reference: 0.000761506 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 64.18071820810707,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.048874 s; reference: 0.000761506 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 287.01877989011956,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.218567 s; reference: 0.000761506 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 2.026802809164749,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00154342 s; reference: 0.000761506 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 6.13428193602962,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00467129 s; reference: 0.000761506 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 7.602573059142331,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00578941 s; reference: 0.000761506 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 10.423489768911956,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00793755 s; reference: 0.000761506 s"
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
        "date": 1798481134441,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.634417723292498,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0014499 s; reference: 0.000887104 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.4683774394315696,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0004155 s; reference: 0.000887104 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.802847242216858,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00426063 s; reference: 0.000887104 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 9.73959310274662,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00864003 s; reference: 0.000887104 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 42.3371712892398,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0375575 s; reference: 0.000887104 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 310.5459528933827,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.275487 s; reference: 0.000887104 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 66.55785003677853,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0590437 s; reference: 0.000887104 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 308.37145813295433,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.273558 s; reference: 0.000887104 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 2.1421084787789963,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00190027 s; reference: 0.000887104 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 6.090461772180899,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00540287 s; reference: 0.000887104 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 7.44898794269819,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00660803 s; reference: 0.000887104 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 10.064768054036072,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0089285 s; reference: 0.000887104 s"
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
        "date": 1798485194934,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.7240619528964682,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00234623 s; reference: 0.00136087 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.5046865154505286,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000686814 s; reference: 0.00136087 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 5.3722887338785545,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.007311 s; reference: 0.00136087 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 10.289261484808279,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0140024 s; reference: 0.00136087 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 50.23568409233189,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0683644 s; reference: 0.00136087 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 355.38591822494976,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.483635 s; reference: 0.00136087 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 64.83998243767746,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0882389 s; reference: 0.00136087 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 307.20478002137344,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.418067 s; reference: 0.00136087 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 2.7927715491314578,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00380061 s; reference: 0.00136087 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 7.1581187804065145,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00974129 s; reference: 0.00136087 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 8.69758776078533,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0118363 s; reference: 0.00136087 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 11.569374059648636,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0157444 s; reference: 0.00136087 s"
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
        "date": 1798485357894,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.4108179022195166,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00166793 s; reference: 0.00118224 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.39558246859415414,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000467675 s; reference: 0.00118224 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.378961957070975,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.005177 s; reference: 0.00118224 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 8.722846552785823,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0103125 s; reference: 0.00118224 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 36.4265312404074,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.043065 s; reference: 0.00118224 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 293.8731801542146,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.34743 s; reference: 0.00118224 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 57.49714441322082,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0679757 s; reference: 0.00118224 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 278.6170350607123,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.329393 s; reference: 0.00118224 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 1.8589411322764962,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00219772 s; reference: 0.00118224 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 5.6058537831186515,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00662749 s; reference: 0.00118224 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 6.737636223954103,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00796553 s; reference: 0.00118224 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 9.35848352788924,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.011064 s; reference: 0.00118224 s"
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
        "date": 1798485940538,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.4214807039749127,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00168742 s; reference: 0.00118708 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.39439584730453886,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000468181 s; reference: 0.00118708 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.477857927491001,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00531559 s; reference: 0.00118708 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 8.785482745942037,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0104291 s; reference: 0.00118708 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 37.78914213311389,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0448589 s; reference: 0.00118708 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 294.2470094783293,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.349296 s; reference: 0.00118708 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 57.087860673643284,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0677681 s; reference: 0.00118708 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 280.4985628646266,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.332975 s; reference: 0.00118708 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 1.8591645578546396,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00220698 s; reference: 0.00118708 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 5.493511832354474,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00652126 s; reference: 0.00118708 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 6.591712970599475,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00782492 s; reference: 0.00118708 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 9.17473658139185,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0108912 s; reference: 0.00118708 s"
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
        "date": 1798512595478,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.2923630139646585,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00225235 s; reference: 0.00174281 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.3569398808651409,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00062208 s; reference: 0.00174281 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 3.8492954930105756,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00670861 s; reference: 0.00174281 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 8.04344753845922,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0140182 s; reference: 0.00174281 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 34.4762273896983,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0600857 s; reference: 0.00174281 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 259.95549555070653,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.453054 s; reference: 0.00174281 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 57.7781926878043,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.100697 s; reference: 0.00174281 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 263.5693092985263,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.459352 s; reference: 0.00174281 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 2.2136762116659487,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00385803 s; reference: 0.00174281 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 4.909490941236909,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00855633 s; reference: 0.00174281 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 6.031010758748293,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0105109 s; reference: 0.00174281 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 8.269948408178335,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.014413 s; reference: 0.00174281 s"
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
        "date": 1798690497972,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.6799050686320731,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00234684 s; reference: 0.00139701 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.5023167352584659,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000701741 s; reference: 0.00139701 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 10.222228346503927,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0142805 s; reference: 0.00139701 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 15.011010666492286,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0209705 s; reference: 0.00139701 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 48.274949553369005,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0674405 s; reference: 0.00139701 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 345.7892862568431,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.483071 s; reference: 0.00139701 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 63.439905541627304,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0886261 s; reference: 0.00139701 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 300.57879942348245,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.419911 s; reference: 0.00139701 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 2.77047893035506,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00387038 s; reference: 0.00139701 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 7.0163556570426655,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00980191 s; reference: 0.00139701 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 8.439464599081715,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.01179 s; reference: 0.00139701 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 11.09003521105605,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0154929 s; reference: 0.00139701 s"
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
        "date": 1798720727828,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.6255216825577072,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00130401 s; reference: 0.000802212 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.4029477245424186,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000323249 s; reference: 0.000802212 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 8.689175679289214,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00697056 s; reference: 0.000802212 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 13.378729064196001,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0107326 s; reference: 0.000802212 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 44.11521393367172,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0353898 s; reference: 0.000802212 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 361.38166843838474,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.289905 s; reference: 0.000802212 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 62.44379291287934,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0500932 s; reference: 0.000802212 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 286.7386065042996,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.230025 s; reference: 0.000802212 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 1.8716305664971602,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00150144 s; reference: 0.000802212 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 6.191243711166148,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00496669 s; reference: 0.000802212 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 7.758764516142868,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00622417 s; reference: 0.000802212 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 10.87394229959375,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00872321 s; reference: 0.000802212 s"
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
        "date": 1798742157314,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]",
            "value": 1.7560963509217522,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0019114 s; reference: 0.00108844 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.48885972375289166,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.000532094 s; reference: 0.00108844 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 9.371894402798718,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0102007 s; reference: 0.00108844 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 13.987859666789385,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0152249 s; reference: 0.00108844 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 44.077151845117,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0479752 s; reference: 0.00108844 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 325.2741129949475,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.354041 s; reference: 0.00108844 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[8]",
            "value": 69.67490017805346,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0758368 s; reference: 0.00108844 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_dmrg_benchmark[12]",
            "value": 315.19668368798995,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.343072 s; reference: 0.00108844 s"
          },
          {
            "name": "test/mps/test_mps_benchmarks.py::test_mps_expect_benchmark",
            "value": 2.2625073729486758,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0024626 s; reference: 0.00108844 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_free_energy_benchmark",
            "value": 6.199006282399336,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00674723 s; reference: 0.00108844 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[static]",
            "value": 7.808013869411133,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.00849854 s; reference: 0.00108844 s"
          },
          {
            "name": "test/meanfield/test_rpa_benchmarks.py::test_rpa_reduced_generator_benchmark[dynamic]",
            "value": 10.548991306806451,
            "unit": "time / mixed reference (median, lower is better)",
            "extra": "median: 0.0114819 s; reference: 0.00108844 s"
          }
        ]
      }
    ]
  }
}