Changelog
=========

All notable changes to QALMA are documented in this file. Version numbers
follow `Semantic Versioning <https://semver.org>`_.


Unreleased
------------------

New features
++++++++++++

* ``qalma.tomography.maxent_tomography`` reconstructs the Max-Ent state with
  given expectation values: the exponential of a linear combination of
  Hermitian operators, :math:`\rho \propto e^{-\sum_a \lambda_a O_a}`. It
  minimizes the convex dual function with the Newton method and a line search
  (the Hessian is the Kubo-Mori covariance matrix), and returns a
  ``TomographyResult`` with the ``GibbsDensityOperator``, the multipliers and
  the diagnostics (``converged``, ``residual``, ``rank``). Dense backend, for
  small supports.
* ``qalma.projections.invariants`` builds an orthonormal basis of the
  operators of a block of sites that are invariant under the symmetries of a
  state (additive charges such as the total ``Sz``, the three components of the
  spin for SU(2), parities, and time reversal), ordered by support, with
  ``invariant_operator_basis``; ``conserved_charges`` finds which charges
  commute with a Hamiltonian or a Gibbs generator. They are the operators from
  which the reduced state of a block of a symmetric state is reconstructed.
* ``build_system`` takes the argument ``site_order`` (``"lattice"``,
  ``"auto"`` or a list of node names), which fixes the order of the
  Jordan-Wigner strings and, by default, of the chain of the matrix product
  states.
* ``MPSGSOperator`` accepts ``permutation="auto"``, an order of the chain
  computed from the couplings of the Hamiltonian.
* ``qalma.spa``: static path approximation (SPA) and SPA+RPA (CSPA).
  ``SPALattice`` describes a Hamiltonian :math:`H=c+\sum_ih^0_i-\frac12\sum_{ab}
  V_{ab}O_aO_b` of sites that are not necessarily equivalent. It is built from
  any operator with terms of one and two sites (``from_operator``), from a
  ``QuadraticFormOperator`` (``from_quadratic_form``), from the local operators
  and the matrix of couplings, or, for identical sites coupled all with all,
  with ``fully_connected``. Each site feels its own field, the projection of
  the static fields of the collective modes. The integral over the static
  fields of the attractive modes (up to three) is a sum on a grid, and the RPA
  factor is computed for each point. Where the RPA breaks down it warns
  (``SPABreakdownWarning``) and uses the saddle point. ``numfields``
  integrates only the modes of largest weight and leaves the static fields of
  the others at their saddle point, with the Gaussian integral around it,
  which allows models with more than three attractive modes (a warning is
  issued if ``numfields`` takes only part of a multiplet of modes of the same
  weight: which ones are integrated is then arbitrary, and the correlations
  can be wrong); if the modes that
  are not integrated are unstable at zero field (they order below that
  temperature) ``log_partition`` warns, because the integral does not
  converge with the grid and more fields have to be integrated. Validated
  against exact diagonalization, the decomposition in total spin multiplets
  and ALPS. The observables (``expectation`` by site, ``correlation`` between
  different sites, and ``thermodynamics``: energy, entropy, specific heat) are
  derivatives of :math:`\ln Z` with respect to a field, a coupling or
  :math:`\beta`, so they are consistent with the SPA or SPA+RPA approximation
  used. ``sample`` samples the static fields with a Metropolis algorithm
  (parallel chains, adaptive step, any number of fields), and
  ``sampled_expectation`` and ``sampled_energy`` average the derivative of
  :math:`\ln W(x)` at fixed :math:`x` over the samples (``SPASamples``, with
  ``rhat`` and the acceptance as diagnostics). ``sampled_log_partition``
  estimates :math:`\ln Z` by Monte Carlo: a direct average over the Gaussian
  measure of the fields at a high temperature, and the integral of the sampled
  energy in :math:`\beta` down to the temperature requested. The repulsive
  modes of the coupling (negative eigenvalues) are accepted: they are never
  integrated but at the saddle point (the repulsive Hartree term), with the
  Gaussian factor of the fluctuations around it and the RPA with their sign.
  ``SPAGibbsDensityOperator.reduce`` (and ``partial_trace``) gives the state of
  one or two sites, reconstructed with ``qalma.tomography.maxent_tomography``
  from the expectation values of the operators of the block that are
  invariant under the symmetries of the state
  (``qalma.projections.invariants``; the conserved spin components are
  detected). ``tomography`` gives the multipliers and the diagnostics.
  The saddle point of the modes that are not integrated is solved with a
  Newton iteration with backtracking, which converges for steep responses.
  The sites with the same local Hamiltonian and operators and the same rows of
  the coupling are computed once, with the weight of their number
  (``equivalent_sites``, exact): a fully connected system costs as a single
  site.
* ``qalma.spa.SPAGibbsDensityOperator``: the Gibbs state
  :math:`e^{-K}/\mathrm{Tr}\,e^{-K}` of a generator of one and two sites in the
  SPA or the CSPA, with the interface of ``GibbsDensityOperator``.
  ``free_energy`` is the :math:`-\ln Z` of the approximation and ``expect``
  evaluates the observables of one and two sites as derivatives of
  :math:`\ln Z`, so they include the RPA fluctuations. ``reduce``,
  ``partial_trace`` and ``to_qutip`` raise ``NotImplementedError``: the
  approximation does not give density matrices.
* The lattice library adds the ``pyrochlore lattice`` (four sites per cell of
  the face-centered cubic lattice, ``4 L^3`` sites).
* Long-range interactions: the ``<PAIRTERM>`` element (an extension of the ALPS
  format) couples pairs of sites chosen by their type, with expressions that
  depend on the displacement between the sites and on site parameters. The
  library adds the ``dipolar``, ``coulomb density`` and ``yukawa density``
  terms and the models ``dipolar spin``, ``coulomb boson Hubbard`` and
  ``yukawa boson Hubbard``. Periodic lattices use the minimum image convention.
* ``<PAIRTERM periodic="ewald" kernel="coulomb">`` and ``kernel="dipolar"``:
  Ewald summation over all the periodic copies of the sample, for lattices
  periodic in the three directions (oblique cells included). The dipolar sum
  accepts ``surface="tinfoil"`` (default) or ``"vacuum"``.
* The variance used by ``compute_t_score`` and ``compute_variance`` in product
  states takes a time linear in the number of terms for one and two-body
  operators (it grew as :math:`N^3` for all-to-all interactions).
* ``build_quadratic_form_from_operator`` and the setup of the RPA project each
  two-site block of a one and two-body operator directly on the local bases,
  instead of decomposing it first as a sum of products. The local mean-field
  spectra of the RPA are obtained from the same blocks.
* Expectation values of a ``QuadraticFormOperator`` in product states, and the
  variance used by ``compute_t_score`` and ``compute_variance``, are computed
  from one-site averages, without expanding the squares. The cost of the
  variance is linear in the number of sites. ``compute_t_score`` and
  ``compute_variance`` also use the locality of Gibbs product states.
* ``qalma.meanfield.variational_mfa``: the default entry point of the
  variational mean-field approximation. It wraps ``symmetry_breaking_mfa``
  (random local perturbation at the start of the self-consistent loop, needed
  e.g. for chiral models without field), is reproducible (``seed=0``) and its
  result is never worse in free energy than the maximally mixed state (also
  for ``symmetry_breaking_mfa`` and ``variational_quadratic_mfa``).
* ``compute_t_score`` normalises the variance by the free energy gained over the
  maximally mixed state, ``N Var / (F[sigma] - F_inf)^2`` (the thermal analogue
  of the V-score). It no longer needs the exact free energy, so it works for
  large systems. The previous definition is used when ``_f_exact`` is given or
  with ``reference="exact"``. It returns ``inf`` for the maximally mixed state.
* ``qalma.projections.project_su2``: projection of a (reduced) state on the
  states invariant under global SU(2) rotations (average over the group, exact
  Haar quadrature); it can be used in ``symmetry_projections``.
* ``su2_restored_statistics``, ``su2_restored_entropy`` and ``su2_orbit_scale``:
  exact entropy, free energy, variance and ``ln Z`` of the SU(2)-restored
  version of a product state (up to 14 spin-1/2 sites). Restoring the symmetry
  lowers the free energy by the entropy gain ``Delta S``, which grows only
  logarithmically with the size. ``su2_orbit_scale`` uses the quantum Fisher
  information of the rotations and is valid for sites of any spin.
* ``GibbsDensityOperator`` (and ``RPAGibbsDensityOperator``) checks its
  ``symmetry_projections``: a function of ``qalma.projections.symmetries``
  given with a positional argument, such as ``partial(project_parity_like,
  "Sx")``, raises ``ValueError`` (the name of the operator goes in the keyword
  ``op_name``). The projections are stored as a tuple.
* HDF5 files store the ``symmetry_projections`` of the Gibbs states when they are
  functions of ``qalma.projections.symmetries`` (by name, in the JSON attribute
  ``symmetry_projections``); other functions are dropped with an
  ``IncompleteStateWarning``. The format version does not change. A second
  reference file, ``test/data/simulation_format1_v0_9_0.h5``, checks that later
  versions read files written by 0.9.0.
* ``GraphDescriptor.complete_coordinates`` places the nodes of graphs without a
  lattice by minimizing an energy (reproducible, ``seed`` argument) instead of
  using random positions.
* ``qalma`` exports ``SystemDescriptor``, ``ModelDescriptor``, ``GraphDescriptor``,
  ``build_system_from_dims`` and ``build_spin_chain``; ``qalma.mps`` and
  ``qalma.gaussian`` are available after ``import qalma`` (imported lazily).
  ``qalma.model``, ``qalma.geometry``, ``qalma.alpsmodels`` and the modules of
  ``qalma.utils`` define ``__all__``.
* All the 161 public functions annotate their parameters and return values.
  New aliases: ``qalma.correlations.reduction.StateLike`` and
  ``qalma.evolution.common.TimeSpan``.
* ``matrix_to_wolfram`` exports integers and complex scalars correctly and raises
  ``TypeError``/``ValueError`` for invalid input; the covariance scalar product
  accepts ``qutip.Qobj`` operands; ``build_quadratic_form_from_operator`` and
  ``decompose_matrix`` accept ``extend_degenerate=True``.
* ``qalma.io.alps``: export of a system to the input files of the legacy
  ALPS 2.x applications (``fulldiag``, ``dirloop_sse``, ``loop``, ...).
  ``export_alps_job`` writes the job (``.in.xml``) and task files, and, when
  the lattice is not the one of the ALPS library, a lattice library with the
  graph written out (``graph_to_alps_xml``). ALPS has no long range terms,
  terms of three or more bodies, nor the parameter ``Alpha`` of the ``spin``
  model: those systems raise ``AlpsExportError``. The geometry can be exported
  on its own when the model cannot (``export_alps_geometry``), if the graph has
  no loops and no site parameters (``check_alps_graph_representable``), and
  ``export_alps_lattice_library`` writes the lattices of the QALMA library that
  have no loops, with their parameters, as a library for ALPS.
  ``export_alps_model_library`` does the same with the models that have no
  long range or loop terms. ``qalma.io.alps_run.run_alps_job`` runs an
  application of ALPS 2.x on the exported job (as a subprocess, so that ALPS
  can live in its own environment) and ``qalma.io.alps_results.read_alps_results``
  reads the HDF5 results of a task: the observables of Monte Carlo runs, or the
  spectrum of a diagonalization.
  ``qalma.io.alps_sign.check_sign_problem`` applies the test of ``checksign`` of
  ALPS (sign problem of the quantum Monte Carlo) to the Hamiltonian of a system,
  and ``run_alps_checksign`` runs ``checksign`` itself.
  The warnings that ALPS prints (for instance, a sign problem) are issued as
  ``AlpsRunWarning`` and kept in ``AlpsRun.warnings``, and
  ``AlpsResults.average_sign`` is the average sign of a Monte Carlo run.
  ``run_alps_job`` removes the output of earlier runs of the job before running
  (``resume=True`` keeps it). It also raises ``AlpsRunError`` when the
  application exits with a non zero status, even if it wrote the result files
  first (as ``dirloop_sse`` does when the cutoff of the expansion is reached:
  ``nnonzero reached the maximum value``, exit status 255), and the message
  suggests ``INITIAL_CUTOFF`` and ``THERMALIZATION``; ``check=False`` only
  records the status in ``AlpsRun.returncodes``.

API changes and removals
++++++++++++++++++++++++

* The subclasses of ``GibbsDensityOperator`` get the arithmetic of the Gibbs
  states automatically (``__init_subclass__``): they no longer have to call
  ``_inherit_gibbs_arithmetic``. ``DensityOperatorMixin._with_prefactor`` is a
  shallow copy that keeps the type and shares the generator and the caches, so
  the subclasses do not have to copy their constructor arguments, and
  ``state / x`` (``x > 0``) keeps the caches of ``state``.
* ``variational_mfa`` tries four random perturbations by default
  (``n_attempts=4``; it was 1): a single attempt can miss the minimum. It is
  about four times slower.
* The default mean field of ``RPAGibbsDensityOperator`` and of the partial
  trace of Gibbs states (``gibbs_meanfield_generator``) is computed with
  ``variational_mfa`` instead of ``variational_quadratic_mfa``, so the
  symmetries of the generator are broken at the start. The plain function can
  stay on a symmetric stationary point that is not a minimum (the XXZ chain in
  a field: free energy -4.566 instead of -4.595), and the RPA built on it is
  unstable.
* The default order of the chain of ``MPSGSOperator`` is now the natural order
  of the site names (``"1[2]"`` before ``"1[10]"``) instead of the
  lexicographic one. This also applies to ``from_mps`` without
  ``permutation``. The integers of ``permutation`` still refer to the
  lexicographic order.
* Combining operators of systems that order their fermionic sites differently
  raises ``ValueError``, and such systems are not equal.
* The parameters of a system, ``system.spec["parms"]``, are read-only:
  modifying them raises ``TypeError``. The operators of the system are cached,
  so a change in place left operators evaluated with the previous values.
  ``SystemDescriptor.with_parms(**changes)`` returns a new system with other
  values of the parameters, which is how to run a parameter sweep. It shares
  the graph, the model and the sites with the original, so it is cheap. It
  cannot change the parameters that define the graph or the local spaces.
* ``build_system``: the parameter ``geometry_name`` was renamed to ``graph``
  (it also accepts a ``GraphDescriptor``). ``geometry_name`` still works, with a
  ``DeprecationWarning``.
* Parameter names unified, without deprecated aliases:
  ``n_body_projection(full_operator=...)`` -> ``operator``;
  ``one_body_from_qutip_operator(sigma0=...)`` and
  ``trim_terms_by_tolerance(rho=...)`` -> ``sigma``; ``project_meanfield`` and
  ``self_consistent_project_meanfield(k_op=...)`` -> ``k``; ``is_empty_op``,
  ``operator_components`` and ``draw_operator(op=...)`` -> ``operator``.
* Removed: ``qalma.settings.VERBOSITY_LEVEL`` (messages go to the ``qalma``
  logger), ``project_operator_to_n_body`` (use ``n_body_projection``),
  ``project_k_to_sep``, ``estimate_log_of_partial_trace``,
  ``n_body_product_projection`` and ``n_body_qutip_projection``.
* ``orthogonalize_basis_gs``, ``_cholesky`` and ``_svd`` are no longer exported
  by ``qalma.scalarprod`` (they remain in ``qalma.scalarprod.orthogonalize``).
  ``orthogonalize_basis_cholesky`` raises ``numpy.linalg.LinAlgError`` for
  linearly dependent operators, as ``_svd`` does.
* ``graph_from_alps_xml`` and ``model_from_alps_xml`` raise ``ValueError`` (with
  the available names) for an unknown geometry or model; before they returned
  ``None``.
* ``to_qutip(block)`` raises ``KeyError`` for names that are not sites of the
  system, in all operators and states (``ProductOperator`` ignored them).
* ``MixtureDensityOperator.to_qutip`` and ``expect`` divide by the sum of the
  weights, so the state is always normalized.
* ``variational_quadratic_mfa`` extends ``numfields`` to include the modes
  degenerate with the last one kept (relative tolerance ``1e-8``), as its
  documentation said. With SU(2) symmetry multiplets are no longer split
  arbitrarily: ``numfields=1`` uses the three fields of the lowest triplet. The
  default of ``numfields`` is 6.
* The labels ``"SX"``, ``"SY"``, ``"SZ"`` of ``PauliStringOperator`` stand now for
  the spin operators ``X/2``, ``-Y/2``, ``-Z/2`` of the library (they were
  aliases of the Pauli matrices).
* The ``Sy`` site operator of ``models.xml`` had the wrong sign; it is now
  ``(S+ - S-)/(2i)`` and satisfies ``[Sx, Sy] = i Sz``. Results odd in ``Sy``
  (e.g. a chiral term ``Sx*(Sy*Sz - Sz*Sy)``) change sign with respect to
  previous versions.
* The Wilson (triple product) term of the ``spin loop`` model was fixed: two
  terms cancelled and ``-Sz(i)*Sy(j)*Sx(k)`` was missing.
* The global operators of a ``SystemDescriptor`` are evaluated when requested,
  not when the system is built, copied or loaded.
* The arithmetic of ``ProductDensityOperator`` and ``QuadraticFormOperator`` goes
  only through the operator dispatch tables (the duplicated ``__add__`` and
  ``__mul__`` methods were removed).
* ``convex_fit_derivative`` returns the derivatives in the order of the input
  data (before, sorted by ``x``).
* The n-body projections have one implementation per kind of term (product,
  dense block, sums through arrays); operators of types without a specific
  projection are projected through their dense block instead of raising
  ``TypeError``. See ``qalma.projections.nbody``.

Bug fixes
+++++++++

* ``variational_quadratic_mfa`` polished the mean field with at most 10
  self-consistent steps, not enough for states close to an instability (about
  200 are needed): the loop stopped before converging, and the result, and the
  RPA free energy built on it, depended on the random start of the optimizer
  (up to ``1e-2`` in the mean-field free energy, ``3e-4`` in ``ln Z`` of the
  RPA at moderate temperatures). The default limit is now
  ``DEFAULT_MAX_SELF_CONSISTENT_STEPS`` (500); the loop stops at the tolerance,
  so the states that converge fast cost the same.
* ``graph_from_alps_xml`` reports malformed lattice descriptions with a
  ``ValueError`` that says what is wrong, instead of failing later with an
  ``IndexError``/``NameError`` or building a wrong graph silently. It checks
  that the dimension of the ``<UNITCELL>`` is that of its ``<LATTICE>``, the
  number of components of the offsets, that edges and loops refer to defined
  vertices, the ``vertices`` attribute, undefined ``ref`` (a typo in a lattice
  or unit cell name gave an empty graph), the range of ``dimension`` in
  ``<EXTENT>``/``<BOUNDARY>``, non-integer or non-positive sizes (and missing
  parameters) and the boundary types (``"periodc"`` was taken as open). It
  warns about missing ``<EXTENT>``, vertices with and without coordinates in
  the same cell, edges that link a site with itself and geometries defined
  twice in a library.
* Comparing two ``GraphDescriptor`` (or ``SystemDescriptor``) objects built
  separately raised ``ValueError`` when the nodes had coordinates.
* ``GraphDescriptor.subgraph`` keeps the order of the nodes (it depended on the
  hashes of their names), so the order of the sites of a subsystem is
  reproducible.
* Lattices built over the face-centered cubic, body-centered cubic or
  hexagonal Bravais lattices could not be loaded (``SyntaxError``) because of
  repeated blanks in the lattice library.
* The basis vectors of the ``oblique lattice`` and ``centered rectangular
  lattice`` Bravais lattices were wrong (**lattices defined over them** get
  new coordinates).
* A basis with two site types referring to the same ``<SITEBASIS>`` could not be
  loaded.

* Coordinates of the sites of lattices: the ``<COORDINATE>`` of the vertices of
  a unit cell are now read in the basis of the lattice, as in ALPS, instead of
  as Cartesian vectors (**user libraries** that relied on the previous reading
  change). Over a 1D lattice, the translation between cells no longer shifts
  the transverse components of a cell. Cells without coordinates no longer get
  different positions on each run. The library now declares geometrically
  regular coordinates for the honeycomb, triangular strip, 2 band chain and
  coupled ladders lattices. Hamiltonians do not change.
* ``graph.lattice`` records ``extents`` and ``boundary``, and subgraphs keep the
  lattice and the parameters of the graph.

* Operators and states: ``ProductDensityOperator * ProductDensityOperator``
  modified its operand and multiplied element by element; ``GibbsDensityOperator
  * number`` and ``state + state`` assumed a normalized generator;
  ``number * QuadraticFormOperator`` did not scale the quadratic part;
  ``compute_dagger`` failed for Python complex numbers.
* Projections: the n-body projection of a dense block or a product operator
  failed with ``AttributeError`` for reference states that are not product states
  (e.g. an exact ``GibbsDensityOperator``); the two-body projection of a
  ``QuadraticFormOperator`` left a three-body offset;
  ``self_consistent_project_meanfield`` and ``project_meanfield`` ignored
  ``proj_func``.
* Mean field: ``variational_quadratic_mfa`` truncated the modes twice in the
  operator implementation (so both implementations now use the same modes);
  ``self_consistent_mf`` logged spurious convergence failures (absolute
  tolerance on the free energy) and reported wrong diagnostics; ``compute_t_score``
  raised ``AssertionError`` when ``_f_exact`` was not given.
* The local basis of quadratic forms could contain non-Hermitian elements;
  ``build_hermitian_basis`` failed with null operators;
  ``find_linearly_independent_rows`` uses a tolerance relative to the scale of the
  matrix.
* RPA: correction silently skipped when the mean field of the environment makes
  the boundary terms project to zero; ``KeyError`` and ``IndexError`` for sites
  without a local generator or with an empty local basis; wrong results and
  ``Unstable RPA`` for local gaps ``beta*Delta`` above ~690 (populations clipped);
  the reduced state of the dynamical RPA drifted with the temperature for gapped
  states.
* Utilities: ``matrix_to_wolfram`` exported only the first row of matrices and
  ``operator_to_wolfram`` sorted the factors of large systems alphabetically
  (``1[10]`` before ``1[2]``); ``fetch_kubo_scalar_product`` and
  ``fetch_kubo_integral_representation_scalar_product`` failed for every input;
  ``draw_operator`` drew a spurious line for one-site operators and failed for
  scalars.
* Test suite: ``QALMA_ALLTESTS`` and ``QALMA_HEAVY_LOWLEVELTESTS`` were read in
  five different ways (``QALMA_HEAVY_LOWLEVELTESTS=0`` ran the heavy tests).

Performance
+++++++++++

* Variational mean field: the free energy, its gradient, the self-consistent
  step and the n-body projections run with arrays (``ProductStateKernel``, also
  for Pauli strings, Pauli sums and tensor products); the damped step backtracks
  by quadratic interpolation and logs a warning when the operator algebra has to
  be used.
* For short-range Hamiltonians ``variational_mfa`` and ``compute_t_score`` scale
  linearly with the number of sites (open Ising and J1-J2 chains at 1024 sites:
  1-3 s each):

  * ``compute_t_score`` evaluates the variance in a product state only over the
    pairs of terms with overlapping supports.
  * ``reference_generators`` selects the softest modes with a sparse eigensolver
    in shift-and-invert mode when the quadratic form has at least
    ``qalma.settings.SPARSE_EIGENSOLVER_MIN_SIZE`` rows and a density at most
    ``SPARSE_EIGENSOLVER_MAX_DENSITY``; degenerate multiplets are checked to be
    complete, with a fall-back to the dense solver (dense couplings, e.g.
    Lipkin, use the dense solver).
  * ``ProductStateKernel.quadratic_form_sparse`` assembles the form as a
    ``scipy.sparse.csr_matrix``; ``quadratic_form`` returns it as a dense array.
  * ``ProductDensityOperator`` computes ``expect`` of a ``BlockOperator`` by
    contracting it with the local states.

* Construction of systems: ``ProductOperator`` shares the ``dimensions`` of the
  system (no longer ``N^2`` memory: 0.82 GB to 0.18 GB at 1024 sites);
  ``build_system`` evaluates the parameters once per bond type and builds only the
  bond operators named in each term.
* Known limit: for all-to-all couplings (Lipkin) the number of terms grows as
  ``N^2``, and so do the construction time and the memory (8 s at 128 sites;
  about 500 s and 9 GB at 1024 sites). At 128 sites, ``variational_mfa`` takes
  2 s and ``compute_t_score`` 0.6 s.
* ``GibbsDensityOperator`` keeps its dense matrix for states of at most
  ``qalma.settings.MAXIMUM_GIBBS_EXACT_PARTIAL_TRACE`` sites (8 by default);
  ``expect`` of a Hamiltonian on 8 sites goes from 300 ms to 50 ms.
* ``safe_exp_and_normalize`` uses the eigendecomposition for Hermitian operators
  up to dimension 1024 (``MAX_EIGH_EXP_DIM``): about 10 times faster for the
  ``128 x 128`` operators of the adaptive MaxEnt evolution, same results to 1e-16.
* ``simplify``, the matrices of block products (``dense_kron``), ``commutator``
  and ``BlockOperator.to_qutip`` avoid intermediate ``Qobj`` and ``numpy.kron``
  overheads: 2 to 3 times faster for sums of products of few sites, and about
  20 % faster adaptive MaxEnt evolutions.
* The fast covariance kernel (``DenseTermCache``) reduces dense terms with one
  matrix product, evaluates pairs with a dot product of cached vectors and reads
  the dense local factors directly; scalar products with warm caches are up to
  3 times faster, the values agree to round-off. Its memory is bounded
  (``MAX_CACHE_BYTES`` = 256 MiB).
* ``orthogonalize_basis_svd`` and ``_cholesky`` skip the coefficients below
  ``1e-14`` times the largest one (SVD: 592 ms -> 37 ms in a typical case);
  ``bogoliubov_reduced`` detects zero modes from the spectrum (about 30 %
  faster for 256 modes).

Benchmarks and documentation
++++++++++++++++++++++++++++

* The benchmarks are organized in sets, one test module each (``make
  benchmark-<set>``, defined in the ``Makefile``; see ``CONTRIBUTING.rst``), with
  new sets ``mps``, ``rpa``, ``operators``, ``orthogonalize``, ``covariance``,
  ``pauli``, ``evolution``, ``correlations``, ``io``, ``gaussian``, ``models`` and
  ``meanfield``. ``make benchmark-dense`` and ``make benchmark-scaling`` measure
  dense linear algebra and the scaling of every case; ``THREADS=n`` fixes the
  BLAS threads and ``BENCHMARK_CHAIN_SIZE`` the size of the chain.
* ``tools/compare_benchmarks.py`` compares the minimum of the rounds and reports
  the tolerance applied to each case; ``.github/workflows/benchmark.yml`` and
  ``tools/dashboard/index.html`` publish a dashboard with one chart per family.
  ``test_reference_benchmark`` now mixes integer arithmetic, a complex matrix
  product and a diagonalization, so normalized results measured before are not
  exactly comparable.
* Benchmark fixes: tests that did not call the ``benchmark`` fixture, a wrong
  ``hasattr`` check, imports that failed with ``CHAIN_SIZE``, and modification of
  the dictionaries of ``test.helper``; the timing benchmarks are skipped by a
  hook of ``test/conftest.py``.
* Documentation: the API reference documents the missing public classes and
  functions (``ProductOperator``, ``QuadraticFormOperator``,
  ``n_body_projection``, ``qalma.io``, ``dynamic_generator_correction``, ...);
  29 broken cross-references and the examples that used names that do not exist
  (``build_system(100)``, ``system.bonds``, ``build_operator``) were fixed; new
  user guide pages *Scalar products and operator bases* and *Utilities: export,
  drawing and fits*, and a section on the threads of the linear algebra library
  in ``configuration.rst``; the docstrings of the scalar products, the
  orthogonalization functions, ``qalma.utils`` and ``Operator.to_qutip``
  describe their parameters and conventions. ``test/test_public_api.py`` checks
  ``__all__`` and the imports of the documentation.


0.9.0
------------------

November 24, 2026.

First public pre-release. The interface of the modules marked as
*experimental* may change before the 1.0.0 release.

Core
++++

* Lattices and models are read from the ALPS XML libraries
  (``graph_from_alps_xml``, ``model_from_alps_xml``) and assembled with
  ``build_system``. Fermionic models (spinless fermions, Hubbard, t-J,
  Kondo lattice) are mapped to qubits with the Jordan-Wigner
  transformation.
* Operators are represented algebraically, as sums of local and few-body
  terms (``LocalOperator``, ``ProductOperator``, ``OneBodyOperator``,
  ``SumOperator``, ``BlockOperator``, ``QuadraticFormOperator``) and as
  Pauli strings and their linear combinations (``PauliStringOperator``,
  ``PauliSumOperator``, ``TensorProductOperator``). Arithmetic,
  commutators, traces and partial traces keep the most structured
  representation available.
* States keep the exponential form :math:`e^{-K}` unevaluated
  (``GibbsDensityOperator``, ``GibbsProductDensityOperator``), together with
  product and block density operators and mixtures.
* Any operator or state can be converted to QuTiP objects (``to_qutip``).

Scalar products and projections
+++++++++++++++++++++++++++++++

* Hilbert-Schmidt, Kubo-Mori-Bogoliubov and quantum covariance scalar
  products, with a fast kernel for the covariance product relative to a
  product state. Operator bases, Gram matrices and hierarchical bases.
* Orthogonal projections onto the :math:`n`-body sectors relative to a
  product state, Max-Ent projection, and projections onto symmetry sectors
  (:math:`\mathbb{Z}_2`, :math:`U(1)`, time reversal).

Evolution
+++++++++

* ``adaptive_maxent_evolution``: restricted Max-Ent evolution in the
  covariance geometry relative to an adaptively recomputed mean-field
  reference state, with leakage-based error control and an optional memory
  closure.
* Truncated power-series evolution, truncated Heisenberg evolution of
  observables, and exact evolution through QuTiP, all returning
  ``Simulation`` objects.

Mean field (experimental)
+++++++++++++++++++++++++

* Self-consistent and variational mean-field approximations for Gibbs
  states, with symmetry-breaking restarts and symmetry restoration.
* Reduced states of Gibbs states with an RPA correction
  (``qalma.meanfield.rpa``, ``RPAGibbsDensityOperator``) and Gaussian
  bosonic states (``qalma.gaussian``).

Matrix product states (experimental)
++++++++++++++++++++++++++++++++++++

* ``MPSGSOperator``: ground state of a Hamiltonian stored as a matrix
  product state, computed with a built-in two-site DMRG that needs only
  NumPy and SciPy. It assumes a non-degenerate ground state, and accepts
  an explicit ordering of the sites along the chain. The terms of the
  Hamiltonian are compressed together in the MPO, so that its bond dimension
  stays moderate also for long-range interactions and for the Jordan-Wigner
  strings of the fermions.

Input and output
++++++++++++++++

* Systems, operators, states and simulations are saved in a documented,
  versioned HDF5 format that does not use Python pickles, including
  ``MPSGSOperator``.

Packaging
+++++++++

* QALMA is distributed under the LGPL-3.0. The ALPS model and lattice
  libraries in ``qalma/lib`` keep the Boost Software License 1.0, whose text
  is installed with the package.
* Python 3.11 or newer is required (tested on 3.11 to 3.14). Runtime
  dependencies: ``numpy>=1.26``, ``scipy>=1.11``, ``qutip>=5.1``,
  ``h5py>=3.10`` and ``packaging``. ``matplotlib`` is optional
  (``pip install "qalma[plot]"``).
* ``qalma.__version__`` is the single source of the version number.
