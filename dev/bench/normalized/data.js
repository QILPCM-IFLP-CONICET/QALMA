window.BENCHMARK_DATA = {
  "lastUpdate": 1796434099924,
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
            "unit": "x reference (median)",
            "extra": "median: 0.0016604 s; reference: 0.00127137 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.374264919002034,
            "unit": "x reference (median)",
            "extra": "median: 0.00047583 s; reference: 0.00127137 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 3.942701731641998,
            "unit": "x reference (median)",
            "extra": "median: 0.00501265 s; reference: 0.00127137 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 7.773479626585436,
            "unit": "x reference (median)",
            "extra": "median: 0.009883 s; reference: 0.00127137 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 43.380233267534116,
            "unit": "x reference (median)",
            "extra": "median: 0.0551525 s; reference: 0.00127137 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 556.951756507484,
            "unit": "x reference (median)",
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
            "unit": "x reference (median)",
            "extra": "median: 0.00171423 s; reference: 0.00145278 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.33485558878990596,
            "unit": "x reference (median)",
            "extra": "median: 0.000486471 s; reference: 0.00145278 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 3.5926763783837794,
            "unit": "x reference (median)",
            "extra": "median: 0.00521936 s; reference: 0.00145278 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 6.968835235349296,
            "unit": "x reference (median)",
            "extra": "median: 0.0101242 s; reference: 0.00145278 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 38.44983388702624,
            "unit": "x reference (median)",
            "extra": "median: 0.0558591 s; reference: 0.00145278 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 498.96878980180753,
            "unit": "x reference (median)",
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
            "unit": "x reference (median)",
            "extra": "median: 0.00223061 s; reference: 0.00189138 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.33824534355566493,
            "unit": "x reference (median)",
            "extra": "median: 0.000639752 s; reference: 0.00189138 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 3.6249720773294016,
            "unit": "x reference (median)",
            "extra": "median: 0.00685622 s; reference: 0.00189138 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 6.729722592104781,
            "unit": "x reference (median)",
            "extra": "median: 0.0127285 s; reference: 0.00189138 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 38.17446849122614,
            "unit": "x reference (median)",
            "extra": "median: 0.0722026 s; reference: 0.00189138 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 476.9481726220519,
            "unit": "x reference (median)",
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
            "unit": "x reference (median)",
            "extra": "median: 0.00144969 s; reference: 0.00109943 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.36528867363126666,
            "unit": "x reference (median)",
            "extra": "median: 0.000401608 s; reference: 0.00109943 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 3.8415790071952176,
            "unit": "x reference (median)",
            "extra": "median: 0.00422353 s; reference: 0.00109943 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 7.405996770967461,
            "unit": "x reference (median)",
            "extra": "median: 0.00814234 s; reference: 0.00109943 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 42.64991700179402,
            "unit": "x reference (median)",
            "extra": "median: 0.0468904 s; reference: 0.00109943 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 654.7798076227116,
            "unit": "x reference (median)",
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
            "unit": "x reference (median)",
            "extra": "median: 0.00249565 s; reference: 0.00176542 s"
          },
          {
            "name": "test/states/test_projections_benchmarks.py::test_nbody_projection_benchmark[sx_A*sx_B*sz_C+ sx_A * sx_B-project_to_n_body_operator-gibbs_sz_as_product-2]",
            "value": 0.4214889374744996,
            "unit": "x reference (median)",
            "extra": "median: 0.000744105 s; reference: 0.00176542 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[0]",
            "value": 4.566146299471538,
            "unit": "x reference (median)",
            "extra": "median: 0.00806117 s; reference: 0.00176542 s"
          },
          {
            "name": "test/meanfield/test_meanfield_benchmarks.py::test_chiral_variational_quadratic_mfa_benchmark[2]",
            "value": 8.26719930669096,
            "unit": "x reference (median)",
            "extra": "median: 0.0145951 s; reference: 0.00176542 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[polarized-single-basis-first-order-2]",
            "value": 52.23395169426705,
            "unit": "x reference (median)",
            "extra": "median: 0.0922149 s; reference: 0.00176542 s"
          },
          {
            "name": "test/evolution/test_evolution_benchmarks.py::test_adaptive_maxent_evolution_benchmark[local-adaptive-memory-2]",
            "value": 663.7526905785851,
            "unit": "x reference (median)",
            "extra": "median: 1.1718 s; reference: 0.00176542 s"
          }
        ]
      }
    ]
  }
}