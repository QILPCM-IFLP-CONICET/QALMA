window.BENCHMARK_DATA = {
  "lastUpdate": 1796381501343,
  "repoUrl": "https://github.com/QILPCM-IFLP-CONICET/QALMA",
  "entries": {
    "QALMA benchmarks (normalized)": [
      {
        "commit": {
          "author": {
            "name": 'Juan Mauricio Matera',
            "username": 'mmatera',
            "email": 'matera@fisica.unlp.edu.ar'
          },
          "committer": {
            "name": 'Juan Mauricio Matera',
            "username": 'mmatera',
            "email": 'matera@fisica.unlp.edu.ar'
          },
          "id": 'e7d948ab3affe5721f8c85e44a67bb3711bd0dc2',
          "message": 'tag v0.9.0',
          "timestamp": '2026-12-04T13:09:23Z',
          "url": 'https://github.com/QILPCM-IFLP-CONICET/QALMA/commit/e7d948ab3affe5721f8c85e44a67bb3711bd0dc2'
        },
        "date": 1795521190,
        "tool": 'customSmallerIsBetter',
        "benches": [
          {
            "name": 'test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[Hamiltonian-project_to_n_body_operator-gibbs_sz_as_product-1]',
            "value": 26.16708488170383,
            "unit": 'x reference (median)',
            "extra": 'median: 0.0427239 s; reference: 0.00163273 s'
         },
         {
            "name": 'test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]',
            "value": 1.0777071327687968,
            "unit": 'x reference (median)',
            "extra": 'median: 0.00175961 s; reference: 0.00163273 s'
          },
          {
            "name": 'test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]',
            "value": 200.17535200257853,
            "unit": 'x reference (median)',
            "extra": 'median: 0.326833 s; reference: 0.00163273 s'
          },
          {
            "name": 'test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]',
            "value": 400.2773625586334,
            "unit": 'x reference (median)',
            "extra": 'median: 0.653546 s; reference: 0.00163273 s'
          },
          {
            "name": 'test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]',
            "value": 47.09865544476029,
            "unit": 'x reference (median)',
            "extra": 'median: 0.0768995 s; reference: 0.00163273 s'
          },
          {
            "name": 'test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]',
            "value": 1300.5534303575346,
            "unit": 'x reference (median)',
            "extra": 'median: 2.12346 s; reference: 0.00163273 s'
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
            "unit": "x reference (median)",
            "extra": "median: 0.0414785 s; reference: 0.0014947 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.864072525515965,
            "unit": "x reference (median)",
            "extra": "median: 0.00129153 s; reference: 0.0014947 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_operator_to_n_body-gibbs_sz_as_product-2]",
            "value": 0.9561307056946323,
            "unit": "x reference (median)",
            "extra": "median: 0.00142913 s; reference: 0.0014947 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 167.1747181627417,
            "unit": "x reference (median)",
            "extra": "median: 0.249876 s; reference: 0.0014947 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 208.38865887263523,
            "unit": "x reference (median)",
            "extra": "median: 0.311479 s; reference: 0.0014947 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 38.83255419224806,
            "unit": "x reference (median)",
            "extra": "median: 0.0580431 s; reference: 0.0014947 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 613.4272889936506,
            "unit": "x reference (median)",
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
            "unit": "x reference (median)",
            "extra": "median: 0.0668422 s; reference: 0.00174227 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1.1967831677331782,
            "unit": "x reference (median)",
            "extra": "median: 0.00208512 s; reference: 0.00174227 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_operator_to_n_body-gibbs_sz_as_product-2]",
            "value": 1.2144715552626801,
            "unit": "x reference (median)",
            "extra": "median: 0.00211594 s; reference: 0.00174227 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 237.05264559601667,
            "unit": "x reference (median)",
            "extra": "median: 0.41301 s; reference: 0.00174227 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 289.16592462870096,
            "unit": "x reference (median)",
            "extra": "median: 0.503806 s; reference: 0.00174227 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 52.15049248889929,
            "unit": "x reference (median)",
            "extra": "median: 0.0908604 s; reference: 0.00174227 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 741.6617734428498,
            "unit": "x reference (median)",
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
            "unit": "x reference (median)",
            "extra": "median: 0.0405552 s; reference: 0.00146099 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.8660847328934869,
            "unit": "x reference (median)",
            "extra": "median: 0.00126534 s; reference: 0.00146099 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_operator_to_n_body-gibbs_sz_as_product-2]",
            "value": 0.9478490969475215,
            "unit": "x reference (median)",
            "extra": "median: 0.0013848 s; reference: 0.00146099 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 3.227749178465343,
            "unit": "x reference (median)",
            "extra": "median: 0.00471571 s; reference: 0.00146099 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 6.500027720898904,
            "unit": "x reference (median)",
            "extra": "median: 0.00949648 s; reference: 0.00146099 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 38.618884715874984,
            "unit": "x reference (median)",
            "extra": "median: 0.0564218 s; reference: 0.00146099 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 554.0658402406159,
            "unit": "x reference (median)",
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
            "unit": "x reference (median)",
            "extra": "median: 0.0689877 s; reference: 0.00173004 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1.29530391817325,
            "unit": "x reference (median)",
            "extra": "median: 0.00224092 s; reference: 0.00173004 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_operator_to_n_body-gibbs_sz_as_product-2]",
            "value": 1.2460888142298634,
            "unit": "x reference (median)",
            "extra": "median: 0.00215578 s; reference: 0.00173004 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.428036262772056,
            "unit": "x reference (median)",
            "extra": "median: 0.00766067 s; reference: 0.00173004 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 8.47203182818447,
            "unit": "x reference (median)",
            "extra": "median: 0.0146569 s; reference: 0.00173004 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 54.417261932807484,
            "unit": "x reference (median)",
            "extra": "median: 0.0941439 s; reference: 0.00173004 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 831.7405432688324,
            "unit": "x reference (median)",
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
            "unit": "x reference (median)",
            "extra": "median: 0.0386585 s; reference: 0.00114829 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 1.0823389561836485,
            "unit": "x reference (median)",
            "extra": "median: 0.00124284 s; reference: 0.00114829 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_operator_to_n_body-gibbs_sz_as_product-2]",
            "value": 1.2017112401893448,
            "unit": "x reference (median)",
            "extra": "median: 0.00137991 s; reference: 0.00114829 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 3.681766801050258,
            "unit": "x reference (median)",
            "extra": "median: 0.00422774 s; reference: 0.00114829 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 7.878040390473754,
            "unit": "x reference (median)",
            "extra": "median: 0.00904628 s; reference: 0.00114829 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 41.587917686181484,
            "unit": "x reference (median)",
            "extra": "median: 0.047755 s; reference: 0.00114829 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 622.2298974979936,
            "unit": "x reference (median)",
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
            "unit": "x reference (median)",
            "extra": "median: 0.0415574 s; reference: 0.0015117 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.8502873593614175,
            "unit": "x reference (median)",
            "extra": "median: 0.00128538 s; reference: 0.0015117 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_operator_to_n_body-gibbs_sz_as_product-2]",
            "value": 0.9212500396894127,
            "unit": "x reference (median)",
            "extra": "median: 0.00139265 s; reference: 0.0015117 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 2.925696039413111,
            "unit": "x reference (median)",
            "extra": "median: 0.00442276 s; reference: 0.0015117 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 6.07297035911511,
            "unit": "x reference (median)",
            "extra": "median: 0.00918049 s; reference: 0.0015117 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 37.836608021682515,
            "unit": "x reference (median)",
            "extra": "median: 0.0571974 s; reference: 0.0015117 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 568.603152352837,
            "unit": "x reference (median)",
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
            "unit": "x reference (median)",
            "extra": "median: 0.053504 s; reference: 0.00192482 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.857702166744622,
            "unit": "x reference (median)",
            "extra": "median: 0.00165092 s; reference: 0.00192482 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_operator_to_n_body-gibbs_sz_as_product-2]",
            "value": 0.9808891419539525,
            "unit": "x reference (median)",
            "extra": "median: 0.00188804 s; reference: 0.00192482 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 3.6093197189020234,
            "unit": "x reference (median)",
            "extra": "median: 0.0069473 s; reference: 0.00192482 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 6.728671014754801,
            "unit": "x reference (median)",
            "extra": "median: 0.0129515 s; reference: 0.00192482 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 38.5316205860776,
            "unit": "x reference (median)",
            "extra": "median: 0.0741665 s; reference: 0.00192482 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 518.8449025398742,
            "unit": "x reference (median)",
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
            "unit": "x reference (median)",
            "extra": "median: 0.0146581 s; reference: 0.001516 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.4417969105604277,
            "unit": "x reference (median)",
            "extra": "median: 0.000669765 s; reference: 0.001516 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 3.520189287358232,
            "unit": "x reference (median)",
            "extra": "median: 0.00533661 s; reference: 0.001516 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 7.079202402129861,
            "unit": "x reference (median)",
            "extra": "median: 0.0107321 s; reference: 0.001516 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 37.78289408600753,
            "unit": "x reference (median)",
            "extra": "median: 0.0572789 s; reference: 0.001516 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 499.66449912488036,
            "unit": "x reference (median)",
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
            "unit": "x reference (median)",
            "extra": "median: 0.00172312 s; reference: 0.00145599 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.33806929595678786,
            "unit": "x reference (median)",
            "extra": "median: 0.000492225 s; reference: 0.00145599 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 3.5433654284395275,
            "unit": "x reference (median)",
            "extra": "median: 0.00515909 s; reference: 0.00145599 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 7.170660864503978,
            "unit": "x reference (median)",
            "extra": "median: 0.0104404 s; reference: 0.00145599 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 38.76840040505402,
            "unit": "x reference (median)",
            "extra": "median: 0.0564463 s; reference: 0.00145599 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 480.9154106505567,
            "unit": "x reference (median)",
            "extra": "median: 0.700207 s; reference: 0.00145599 s"
          }
        ]
      }
    ]
  }
}
