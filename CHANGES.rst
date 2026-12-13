Changelog
=========

All notable changes to QALMA are documented in this file. Version numbers
follow `Semantic Versioning <https://semver.org>`_.


Unreleased
------------------

API
+++

* New ``qalma.projections.project_su2``: projection of a (reduced) state on
  states invariant under global SU(2) rotations of the total spin, as the
  average over the group (exact Haar quadrature). The reduced state of the
  projection of a state is the projection of its reduced state, so it can be
  used in ``symmetry_projections``.
* New ``qalma.projections.su2_restored_statistics``, ``su2_restored_entropy``
  and ``su2_orbit_scale``: exact entropy, free energy, variance and ``ln Z`` of
  the SU(2)-restored version of a product state, for up to 14 spin-1/2 sites,
  from the decomposition in sectors of total spin. For an SU(2)-invariant
  generator, restoring the symmetry lowers the free energy by the entropy gain
  ``Delta S``, which grows only logarithmically with the size.
* ``su2_orbit_scale`` uses the quantum Fisher information of the rotations, so
  it is valid for sites of any spin (for spin 1/2 it reduces to the Bloch
  vectors). The exact sector decomposition is limited to spin-1/2 sites.
* ``compute_t_score`` normalises the variance by the free energy gained over the
  maximally mixed state, ``N Var / (F[sigma] - F_inf)^2`` (the thermal analogue
  of the V-score, which it reproduces for ``beta -> infinity``). It no longer
  needs the exact free energy, so it works for large systems. The previous
  definition (``(F - F_exact)^2`` in the denominator) is used when
  ``_f_exact`` is passed or with ``reference="exact"``. It returns ``inf`` for
  the maximally mixed state.
* New ``qalma.meanfield.variational_mfa``: the default entry point of the
  variational mean-field approximation. It wraps ``symmetry_breaking_mfa``
  (random local perturbation at the start of the self-consistent loop, which
  is needed e.g. for chiral models without field) and is reproducible by
  default (``seed=0``). ``variational_quadratic_mfa`` remains the underlying
  optimiser.
* Fixed the Wilson (triple product) term of the ``spin loop`` model in
  ``models.xml``: two terms cancelled and ``-Sz(i)*Sy(j)*Sx(k)`` was missing.
* ``symmetry_breaking_mfa`` includes the maximally mixed state as a candidate,
  so its result is never worse in free energy than that state (as for
  ``variational_quadratic_mfa``).
* In ``build_system``, the parameter ``geometry_name`` was renamed to ``graph``,
  and now accepts also a ``GraphDescriptor``. ``geometry_name`` is kept for
  compatibility, but shows a ``DeprecationWarning``.
* ``qalma.settings.VERBOSITY_LEVEL`` was removed. It was not connected to the
  library (only a helper of the test suite read it); the messages of QALMA go
  to the ``qalma`` logger, whose level is set with ``logging``.
* ``GibbsDensityOperator`` (and ``RPAGibbsDensityOperator``) checks its
  ``symmetry_projections``. A function of ``qalma.projections.symmetries``
  given with a positional argument, such as
  ``partial(project_parity_like, "Sx")``, raises ``ValueError``: the argument
  took the place of the state, and the projection failed when it was first
  applied. The name of the operator goes in the keyword ``op_name``. A missing
  or unknown keyword, a single projection that is not in a sequence, and an
  element that is not callable are errors too. The projections are stored as
  a tuple. ``broken_symmetries`` no longer takes a positional argument of a
  ``partial`` as the name of the operator.
* HDF5 files: the ``symmetry_projections`` of the Gibbs states are stored
  when they are functions of ``qalma.projections.symmetries``, as they are or
  through ``functools.partial`` with ``op_name``. They are stored by name, in
  the JSON attribute ``symmetry_projections``, and looked up only in that
  module when the file is read. Other functions are still dropped with an
  ``IncompleteStateWarning``. The format version does not change: older
  versions ignore the attribute.
* A second reference file of the HDF5 format,
  ``test/data/simulation_format1_v0_9_0.h5``, written by QALMA 0.9.0, checks
  that later versions read the types ``pauli_string``, ``pauli_sum``,
  ``tensor_product`` and ``mps_gs``.
* Names of parameters, to use the same name for the same concept (no
  deprecated aliases: positional calls are not affected):
  ``n_body_projection(full_operator=...)`` -> ``operator``;
  ``one_body_from_qutip_operator(sigma0=...)`` and
  ``trim_terms_by_tolerance(rho=...)`` -> ``sigma`` (the reference state, as
  in the other projections and scalar products); ``project_meanfield`` and
  ``self_consistent_project_meanfield(k_op=...)`` -> ``k``;
  ``is_empty_op``, ``operator_components`` and ``draw_operator(op=...)`` ->
  ``operator``. ``tools/run_dynamics.py`` and ``tools/run_dynamics2D.py``
  called ``n_body_projection`` with ``nmax=``, which raised ``TypeError``;
  they use ``n_max=``.
* Type annotations: all the 161 public functions (those in the ``__all__``
  of their modules) annotate their parameters and return values. New
  aliases: ``qalma.correlations.reduction.StateLike`` (a QALMA state or a
  qutip ``Qobj``) and ``qalma.evolution.common.TimeSpan`` (a sequence or 1D
  array of times). The docstrings of ``find_ref`` (it takes and returns XML
  elements, not dicts), ``eval_expr``, ``fidelity`` and ``compute_dagger``
  describe their parameters and results.
* The modules of ``qalma.utils`` (``convexfit``, ``evaluation``, ``inout``,
  ``visualization``) define ``__all__``. ``from qalma.utils.evaluation import *``
  no longer exports the table ``default_parms`` and the modules they import.
* ``GraphDescriptor.complete_coordinates`` places the nodes of graphs without
  a lattice by minimizing an energy (``1/distance`` repulsion between all
  pairs, springs ``k_0/(1+type)**2`` along the bonds and a weak trap), instead
  of using random positions. Nodes with coordinates are kept fixed. The layout
  is reproducible (``seed`` argument).
* ``qalma`` exports ``SystemDescriptor``, ``ModelDescriptor``,
  ``GraphDescriptor``, ``build_system_from_dims`` and ``build_spin_chain``,
  which the documentation and the examples used from ``qalma.model`` and
  ``qalma.geometry`` (those imports keep working). ``qalma.mps`` and
  ``qalma.gaussian`` are now available after ``import qalma`` (they are
  imported when they are first used, so ``import qalma`` is not slower).
* ``qalma.model``, ``qalma.geometry`` and ``qalma.alpsmodels`` define
  ``__all__``: ``from qalma.model import *`` no longer exports ``numpy``,
  ``qutip`` and the other modules they import.
* ``graph_from_alps_xml`` and ``model_from_alps_xml`` raise ``ValueError``,
  with the list of the available names, when the library has no geometry or
  model with the requested name. Before, they returned ``None`` and the error
  appeared later (``build_system`` raised ``AssertionError``).
* ``graph_from_alps_xml`` uses the default values of the parameters of the
  XML library (for instance ``a=1`` of the chain lattices) to compute the
  coordinates of the sites. Before,
  ``graph_from_alps_xml("chain lattice", parms={"L": 4})`` failed with a
  ``TypeError`` unless ``a`` was given (``build_system`` was not affected: it
  always passes ``a``).
* Documentation: ``Models and Hamiltonians`` imported ``build_operator`` and
  ``symmetry_projector``, which do not exist, and ``Systems`` and
  ``Models and Hamiltonians`` called ``build_system`` with a model and a graph
  and with a geometry that does not exist (``"open chain"``). They now use
  ``build_system(geometry, model, **parameters)`` and
  ``SystemDescriptor.global_operator`` / ``site_operator`` /
  ``bond_operator``. ``Configuration`` explains which values of
  ``qalma.settings`` can be changed at run time. A test
  (``test/test_public_api.py``) checks ``__all__`` and every
  ``from qalma... import ...`` of the documentation.
* Documentation (API reference): the classes ``ProductOperator``,
  ``ScalarOperator``, ``SumOperator``, ``OneBodyOperator`` and
  ``QuadraticFormOperator`` and the function ``n_body_projection`` were
  rendered but had no entry in the index (the documentation of their modules
  was marked ``:no-index:``), so no cross-reference to them could be resolved.
  They are indexed now, and the duplicated entries that this produced for the
  attributes of the dataclasses are avoided with ``napoleon_use_ivar``. The
  modules ``operators.pauli``, ``operators.pauli_sum``,
  ``operators.tensor_product`` and ``meanfield.symmetry_breaking`` and the
  functions, exceptions and constants of ``qalma.io`` (``save_operators``,
  ``load_operators``, ``HDF5FormatError``, ``PickleNotAllowedError``, ...) are
  now in the reference. ``compute_variance``, ``trim_terms_by_tolerance`` and
  ``one_body_from_qutip_operator``, exported by their packages, are in the
  ``__all__`` of the modules that define them. ``meanfield.symmetry_breaking``
  has an ``__all__`` too: without it the reference documented the ``Operator``
  that the module imports, and Sphinx warned about an ambiguous reference to
  ``Operator``.
* Documentation (guides): 29 cross-references that did not resolve (they used
  the name that a package re-exports instead of the module that defines the
  object) were fixed; the examples used site names (``site0``, ``site1``) and attributes
  (``system.bonds``) that do not exist, and ``build_system(100)``.

States
++++++

* ``GibbsDensityOperator`` keeps its dense matrix after computing it, for the
  states of at most ``qalma.settings.MAXIMUM_GIBBS_EXACT_PARTIAL_TRACE``
  sites (8 by default). Before, ``to_qutip``, ``to_qutip_operator``, the exact
  ``partial_trace`` and each term of ``expect`` exponentiated :math:`-K` again:
  with 8 sites, ``expect`` of a Hamiltonian went from 300 ms to 50 ms, and
  repeated calls on the same state from 300 ms to 5 ms. The matrix is
  recomputed if ``k`` is replaced, and the callers receive copies. The memory
  is ``16 * 4**sites`` bytes (1 MB with 8 sites).

* ``safe_exp_and_normalize`` (the exponential of the generators of the Gibbs
  states, of the local states and of the partial traces) computes the
  exponential of a Hermitian operator of dimension up to 1024
  (``qalma.qutip_tools.tools.MAX_EIGH_EXP_DIM``) from its eigendecomposition,
  and not with ``Qobj.expm`` and the sparse eigenvalue solver that chose its
  shift. For the dense ``128 x 128`` operators of the adaptive MaxEnt evolution
  it takes 2.6 ms instead of 27-40 ms (and more when the norm of the operator
  is larger), with a difference to ``expm`` below 1e-16; at ``1024 x 1024``
  1.2 s instead of 1.7 s. The adaptive MaxEnt evolution of a local perturbation
  with ``CHAIN_SIZE=10`` goes from 520-750 ms to 440-465 ms, and its time is
  more stable. Non-Hermitian operators use the previous algorithm.

Operators
+++++++++

* ``ProductOperator`` shares the ``dimensions`` of the system instead of
  storing a copy for each operator: the memory of the construction no longer
  grows as ``N^2`` (0.82 GB to 0.18 GB for an Ising chain of 1024 sites).
  ``build_system`` evaluates the parameter expressions once per bond type and
  only builds the bond operators named in the expression of each term.

* ``simplify`` of sums of products groups the products that act on the same
  small block (fewer than 6 sites) with Kronecker products of dense matrices,
  instead of building a ``BlockOperator`` and a ``Qobj`` for each product.
  The matrix of each product over its block is kept in the term, and the
  ``Qobj`` of the block is built with ``fast_from_scipy``, so the algorithms
  that simplify many sums that share terms (Gram-Schmidt) do not pay again for
  them. The square of ``-sx_total - sx_total^2/(N-1)`` takes less than half of
  the time: 42 ms -> 18 ms for ``N=10``, 177 ms -> 74 ms for ``N=20``; and
  Gram-Schmidt of the two-body basis, 77 ms, is not slower.
* The matrix of each product over its block is built with ``dense_kron``
  (``qalma.operators.utils``) instead of ``numpy.kron``: for the small local
  factors, ``numpy.kron`` spends most of its time in the Python code that
  prepares the axes (7 us against 1.2 us for two 2x2 matrices). ``simplify`` of
  the square of ``-sx_total - sx_total^2/(N-1)`` goes from 390 ms to 131 ms
  (``N=10``) and from 1.5 s to 0.53 s (``N=14``).
* ``commutator`` of two terms of which one is a ``BlockOperator`` extends each
  operand once to the union of the blocks, and builds
  ``a b - b a`` from those two extensions. Before, the products ``a * b`` and
  ``b * a`` extended each operand separately (4 extensions with ``qutip.tensor``
  and ``Qobj.permute``, 20-60 us each). The result is the same
  ``BlockOperator``. The adaptive MaxEnt evolution of the benchmarks
  (``local-adaptive-memory-2``, ``N=10``) went from 495-545 ms to 436-439 ms,
  and ``local-single-basis-first-order-2`` and ``-3`` from 36 to 34 ms and from
  57 to 52 ms.
* ``BlockOperator.to_qutip`` extends and permutes the operator on the data of
  the ``Qobj`` (``qalma.qutip_tools.tools.extend_and_permute``): the scaling by
  the prefactor, the Kronecker products with the identities and the permutation
  are applied to the qutip data, and the ``Qobj`` is built once, with cached
  ``Dimensions``. The matrix, its dimensions and its data type are the same;
  most of the time of ``qutip.tensor`` and ``Qobj.permute`` for these small
  operators is spent building the dimensions from lists (17 us instead of 70 us
  for the two extensions of a commutator). The adaptive MaxEnt evolution of the
  benchmarks (``local-adaptive-memory-2``, ``N=10``, one BLAS thread) goes from
  285-290 ms to 245 ms.

Scalar products
+++++++++++++++

* The reduction of a dense term onto the overlap of a pair
  (``DenseTermCache._reduce_dense``) is one matrix product with the entries of
  the reference state on the rest of the sites, instead of one tensor
  contraction per site: 8.9 us -> 2.3 us for the 3466 reductions of
  ``local-adaptive-memory-2``. The scalar products with cold caches take
  between 0.5 and 0.6 times as much for the square of the Hamiltonian
  (``covariance`` benchmarks, ``N=10``; median 0.71 of the whole set), the
  Gram matrices of the bases of 4 sites take 0.6 times as much (median 0.80
  of the set), and the evolutions ``local-adaptive-memory-2`` and ``-3`` go from
  314 ms to 290 ms and from 253 ms to 232 ms. The values agree with the
  previous ones to round-off.

* The fast covariance kernel evaluates a pair of terms, at least one of them
  dense, with a dot product of two cached vectors (the entries of
  :math:`\sigma_O A_O` and of :math:`B_O^T`, for the reduction onto the overlap
  :math:`O`), instead of two matrix products and a trace. The pairs of
  products keep the evaluation site by site. Replaying the 202 scalar
  products of ``local-adaptive-memory-2`` (``N=10``) with warm caches takes
  107 ms -> 37 ms, and the evolution goes from 462 ms to 415 ms
  (``local-adaptive-memory-3``: 364 ms -> 318 ms); ``polarized`` does not
  change. A single product with cold caches is between 6% faster and 3-5%
  slower (the vectors are built once per term and overlap). The values agree
  with the previous ones to round-off (1e-15). The cache also keeps a
  reference to the term of every new entry after being cleared by its size
  limits: before, the ``id`` of a term that could be freed was left in the
  keys of the reductions. The entries of the cache grow with the number of
  terms: the scalar product of the square of the Hamiltonian with itself has
  122 751 entries (58 MB) with 50 sites, and reaches
  ``MAX_CACHE_ENTRIES`` at about 65 sites (see the comment of that constant).

* The cache of the fast covariance kernel (``DenseTermCache``) is also bounded
  in memory: it is cleared when the arrays that it holds take more than
  ``qalma.scalarprod._cov_fast.MAX_CACHE_BYTES`` (256 MiB). The limit on the
  number of entries did not bound the memory: the tensors of the dense terms
  take up to 64 KiB, so 200 000 entries could take several GiB in a scalar
  product used with many different operators. The time of the kernel does not
  change (140 ms and 142 ms for the scalar product of the square of the
  Hamiltonian with itself, 20 sites).

* ``orthogonalize_basis_svd`` and ``orthogonalize_basis_cholesky`` do not
  build the terms of the linear combinations whose coefficient is zero within
  the rounding errors (below ``1e-14`` times the largest entry), and the
  symmetric method computes ``sqrtm`` of the inverse Gram matrix once, and not
  once for each coefficient. The inverse of the Gram matrix of a structured
  basis has many of these coefficients, and they made each operator of the
  result a sum of as many terms as operators in the basis, which made the
  verification of the orthonormality (the largest cost) slow. With the 45
  nearest-neighbour two-body operators of the first 6 sites of a 20 site chain: covariance, SVD
  592 ms -> 37 ms and Cholesky 115 ms -> 28 ms. The default method
  (Gram-Schmidt) is not changed, and the results are the same within rounding
  errors. ``orthogonalize_basis_svd`` returns an empty list for an empty basis
  without calling ``scipy.linalg.sqrtm``, which fails with empty matrices in
  old versions of scipy.

* The fast covariance kernel reads the dense local factors of the product
  state, instead of building the ``Qobj`` of every site first. The first
  evaluation with a new scalar product of a sum of one-body terms (``Sx``
  total, 20 sites) went from 1.8 ms to 0.7 ms, and it is now faster than the
  general implementation (1.0 ms) for all the sizes tried: before, it was
  twice as slow. No size threshold is needed.

Mean field
++++++++++

* The kernel of the variational mean field (``ProductStateKernel``) flattens
  Pauli strings, Pauli sums and tensor products into dense blocks, so these
  Hamiltonians use the array implementation too (the operator route remains
  for other operators and for blocks of more than six sites).
* The damped self-consistent step (``search_step``) backtracks by quadratic
  interpolation with the known slope, and refines the accepted step with the
  minimizer of the parabola (one extra free energy when it applies). It
  accelerates the convergence (in a chain at 8 sites and ``beta=1.5`` the free
  energy is converged to 1e-7 in 10 steps) and is never worse than the full
  step in the free energy of a step.
* ``self_consistent_mf`` logs a warning when it uses the operator algebra
  (operators that the kernel does not support, or blocks of more than six
  sites): that implementation takes full steps, and the free energy is not
  guaranteed to decrease at every step.

* The scores and the optimisation scale linearly with the number of sites for
  short-range Hamiltonians (open Ising and J1-J2 chains at 1024 sites: about
  1-3 s each). The changes are:

  * ``compute_t_score``: the variance in a product state only evaluates the
    pairs of terms with overlapping supports (the covariance of the others
    vanishes), instead of squaring the whole operator.
  * ``reference_generators`` selects the softest modes of the coupling with a
    sparse eigensolver in shift-and-invert mode when the quadratic form has
    at least ``qalma.settings.SPARSE_EIGENSOLVER_MIN_SIZE`` rows and a density
    at most ``SPARSE_EIGENSOLVER_MAX_DENSITY``. Degenerate multiplets are
    checked to be complete, with a fall-back to the dense solver. Dense
    couplings (e.g. Lipkin) keep using the dense solver.
  * ``ProductStateKernel.quadratic_form_sparse`` assembles the quadratic form
    as a ``scipy.sparse.csr_matrix``; ``quadratic_form`` returns the same
    matrix as a dense array.
  * ``ProductDensityOperator`` computes the expectation value of a
    ``BlockOperator`` by contracting it directly with the local states.

* Known limit: for all-to-all couplings (Lipkin) the number of terms grows as
  ``N^2``, so the construction and the memory grow as ``N^2`` (8.7 GB at
  1024 sites) and ``compute_t_score`` as ``N^3`` (94 s at 128 sites).

Gaussian states
+++++++++++++++

* ``bogoliubov_reduced`` (and so ``build_boson_system_from_quadratic_form``)
  detects the zero modes from the spectrum of the form (``eigvalsh``)
  instead of computing a spectral norm by SVD and all the eigenvectors, which
  are only needed if there are static modes. The products with the matrix of
  the quadratures (``quadrature_map``) are made by blocks, and the
  Bogoliubov transformation uses the diagonal commutator matrix directly.
  For 256 modes, a stable form goes from 439 ms to about 300 ms and a form
  with a zero mode from 701 ms to about 450 ms
  (``build_boson_system_from_quadratic_form``); the results are the same up
  to rounding (the basis ``T`` of a degenerate or reduced subspace can change,
  the frequencies and the contractions do not).

Benchmarks
++++++++++

* The benchmarks are organized in sets, one test module each (``make
  benchmark-<set>``), listed in the ``Makefile``. The structure of a module, and
  how to add one, is in ``CONTRIBUTING.rst``.
* ``test_reference_benchmark`` measures integer arithmetic in Python, a product
  of complex matrices and a diagonalization, in similar shares, instead of only
  Python integers. The normalized results measured before are not exactly
  comparable.
* New sets ``mps`` (DMRG and correlations) and ``rpa`` (free energy and reduced
  generators), with cases in the dashboard.
* ``tools/dashboard/index.html``: one chart for each family of benchmarks, with
  a curve for each case, in logarithmic scale. It has to be copied to
  ``dev/bench/normalized`` in the branch ``gh-pages``.


Running and comparing
~~~~~~~~~~~~~~~~~~~~~

* ``tools/compare_benchmarks.py`` compares the minimum of the rounds
  (``--stat min``, before the mean) and adds no spread to the tolerance
  (``--spread none``, before the standard deviations of both runs): a change is
  flagged when it exceeds ``--threshold`` (5%). In repeated runs of the same
  code (``tools/benchmark_reproducibility.py``) the minimum is the most
  reproducible statistic, and the standard deviations made the tolerance so
  wide that a slowdown of 10% was detected in about 20% of the benchmarks
  (97% now, with 3% of false alarms). ``--stat mean`` and ``--spread stddev``
  give the previous behavior. ``tools/benchmark_reproducibility.py`` measures
  the false alarms of each combination from runs of the same commit.

* New dashboard of the performance: ``.github/workflows/benchmark.yml`` runs
  ``make benchmark-dashboard`` on each push to ``master`` (and on demand) and
  publishes the history of the times in the GitHub Pages of the repository
  (``gh-pages``, ``dev/bench``, with ``github-action-benchmark``; the alerts
  do not fail the job). It runs seven cases chosen in
  ``test/dashboard_benchmarks.py``, in about 20 s with 10 sites: a reference
  benchmark to calibrate the runner, the variational mean field of a generator
  with three-body terms (see *New benchmarks*), two MaxEnt evolutions (adaptive
  with memory from a local perturbation, and single basis from a polarized
  state) and two projections. The tests are marked with ``dashboard`` and
  ``test/test_dashboard_benchmarks.py`` checks that they exist.
  A second dashboard (``dev/bench/normalized``) shows the times divided by
  that of the reference benchmark of the same run
  (``tools/normalize_benchmarks.py``), because the runners differ in CPU and
  load.
* The sets are defined only in the ``Makefile`` (``BENCHMARK_SETS`` and
  ``BENCHMARK_FILES_<set>``), and the targets ``benchmark-<set>`` are generated
  from them. ``tools/compare_benchmarks.py`` and
  ``tools/set_benchmark_reference.py`` read the same definitions through
  ``tools/benchmark_sets.py`` (each had its own list, and a new set had to be
  added to the three), and ``test/test_benchmark_sets.py`` checks that the files
  exist and that every ``test/<subject>/test_*_benchmarks.py`` is a set.
* ``make benchmark-dense`` runs the benchmarks of dense linear algebra (raw
  ``matmul``/``eigh``/``expm``, exact Gibbs states, RPA, symmetry-breaking
  mean field and DMRG). ``make benchmark-check`` runs every benchmark once,
  without timing, on a short chain (``BENCHMARK_CHECK_CHAIN_SIZE``, 10 by
  default), to check that they work before the long runs.
* ``make benchmark-scaling`` (``tools/benchmark_scaling.py``) runs every case
  once with chains of several lengths, with a limit of time and memory,
  projects the cost of each case to ``BENCHMARK_CHAIN_SIZE`` (repeating the
  growth per site of the last steps), and reports the cases that fail, that do
  not finish, or that are projected to take more than 60 s per call, together
  with the projected total time. It does not ask for a growth slower than a
  given polynomial: an input of N**4 terms, as the operators of
  ``test_projections_benchmarks.py``, grows with N**4 to N**5. A run that
  exceeds ``--timeout`` is not blamed on the test that was running, unless it
  had been running for much longer than before.
* The size of the chain is the ``make`` variable ``BENCHMARK_CHAIN_SIZE`` (20
  by default; it is not ``CHAIN_SIZE``, which may be exported in the shell for
  the regular tests). It is stored in ``extra_info["chain_size"]``, and
  ``compare_benchmarks`` refuses to compare files run with different sizes
  (exit status 3), since the identifiers do not depend on it. It warns if a
  file does not record the size (saved by older versions).
* The targets do not run under the profiler any more: it multiplied by 2.5 to 3
  the time of the cases of pure Python, not by the same factor in all of them
  (``simplify`` of the quadratic forms: 1008 to 2528 ms; ``partial_trace``: 106
  to 334 ms), and the times that ``pytest-benchmark`` saved were the profiled
  ones. Add ``BENCHMARK_PROFILE=1`` to profile (the profiles go to
  ``prof/<branch>``, which git ignores): the results are saved with the suffix
  ``_profiled`` and ``extra_info["profiled"]``, and ``compare_benchmarks`` does
  not compare profiled and not profiled files (exit status 3). The references
  saved before this change were profiled: regenerate them.
* The targets accept ``THREADS=n`` to fix the threads of BLAS
  (``OPENBLAS_NUM_THREADS``, ``MKL_NUM_THREADS``, ``OMP_NUM_THREADS``). Every
  benchmark (``test/conftest.py``) records in ``extra_info["backend versions"]``
  and ``extra_info["blas"]`` the versions of the backend libraries, the BLAS
  libraries, their threads and the available CPUs, and warns if the threads of
  all the libraries add up to more than the CPUs, or if several BLAS libraries
  are loaded (for instance numpy and scipy from pip wheels): the benchmarks
  with small matrices can then become orders of magnitude slower. It also
  records the physical cores (Linux) and warns if a pool has more threads than
  physical cores, which makes the short calls slower in the machines measured.
* The timing benchmarks are skipped by a hook of ``test/conftest.py`` (also if
  ``pytest-benchmark`` is not installed) instead of a ``skipif`` in each
  module. ``BENCHMARKS=0``, ``false``, ``no`` and ``off`` now disable them
  (before, any non-empty value enabled them), also in the validation tests that
  use the variable.
* ``compare_benchmarks`` reports the tolerance actually applied to each
  benchmark (before, it printed the ``--threshold`` argument) and the
  benchmarks that are not in the reference. New options: ``--stat
  {mean,median,min}`` (statistic used as the time, ``mean`` by default) and
  ``--fail-on-regression`` (exit status 2 if any benchmark became slower).
  ``set_benchmark_reference`` took ``main`` as the reference branch (it is
  ``master``) and ignored the ``dense`` benchmarks.

Shared tools
~~~~~~~~~~~~

``test/benchmark_utils.py`` has the tools that the benchmarks share, tested in
``test/test_benchmark_utils.py`` (with a fake clock and a fake ``benchmark``
fixture, so ``pytest-benchmark`` is not needed):

* ``run_benchmark`` makes an unmeasured call before the rounds, so the first
  call (slower because of lazy initializations and caches) does not inflate the
  mean and the standard deviation. It repeats the calls of the fast functions
  in each round until it lasts 1 ms (some benchmarks of a few microseconds were
  timed with one call per round; the statistics are still per call), and adds
  rounds to the short benchmarks until they last ``BENCHMARK_MIN_TIME`` seconds
  (0.02 by default), up to 30, so that a benchmark of a few milliseconds is not
  decided by three samples. ``rounds`` is the minimum; the benchmarks of
  ``test_dense_benchmarks.py`` keep five.
* ``cold`` is a ``setup`` that gives each round a deep copy of the operators,
  because they cache the results of ``simplify``, ``to_qutip`` and
  ``partial_trace`` (the second call is up to 3600 times faster) and a deep
  copy of a used object copies the cache too. The templates must be snapshots
  taken at import, because the objects of ``test.helper`` are shared with the
  other tests. ``case`` builds the explicit identifiers of the cases.
* ``test_reference_benchmark`` is in every module (before, only in ``gram`` and
  ``commutators``).

Corrections to the existing benchmarks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Several benchmarks did not measure what they claimed. The files saved before
these changes cannot be compared with the new ones: regenerate the references
(``make benchmark`` on ``master``, and ``make benchmark-set-reference``).

* Tests that returned without calling the ``benchmark`` fixture, so they
  "passed" without measuring anything, no longer generate their cases: the exact
  Gibbs states of more than 8 sites and the pairs of states that are not
  product operators in ``expect`` and ``fidelity`` (308 of 616 and 1911 of 1936
  cases with ``CHAIN_SIZE=20``), the projections with ``nbody`` not smaller than
  the number of sites of the term (1248 of the 3313 cases at ``CHAIN_SIZE=10``;
  the projection returns the operator untouched), and the cases of ``gram`` and
  of the iterated commutators that repeat another case (the basis generated by
  ``Sz_total`` has one operator; the bases of ``SX_TOTAL`` of depth 3 and 4 are
  the one of depth 2, so 20 of 45 cases remain; the commutator
  ``[H+Sz_Total, Sz_Total]`` is zero, so only depth 2 remains). Tests check that
  the remaining cases are not trivial (``test_bases_are_not_trivial``,
  ``test_commutators_do_not_vanish``, ``test_term_sites_match_name``). The
  bases that remain in ``gram`` are small (3 to 5 operators, less than 5 ms with
  ``CHAIN_SIZE=10``); depths of ``SX_A`` of 5 and 6 would cover larger matrices
  (the basis of depth 6 takes 11 s to build and its Gram matrix 1.5 s), but their
  operators are very complicated.
* ``test_cross_gram_matrix_benchmark`` tested ``hasattr(sp,
  "cross_gram_matrix")``, which never exists, so it always timed a brute force
  loop; it is now ``test_compute_cross_gram_matrix_benchmark`` and times
  ``compute_cross_gram_matrix``. ``test_one_body_product_projector_benchmark``
  and ``test_product_projectors_benchmark`` selected the terms with
  ``hasattr(term, "sites_op")`` (it is ``site_factors``), so they never measured
  anything; they now generate 64 and 1024 cases (with ``CHAIN_SIZE`` of 8 or
  more), so ``make benchmark-projections`` takes longer. ``make
  benchmark-projections`` no longer uses ``--ff``, which reordered the tests.
* ``test_brute_force_gram_matrix_benchmark`` computed each diagonal scalar
  product twice; it now computes each one once. The commutators ``[H, SX_A]``
  were labelled ``[H+Sz_Total, SX_A]``. ``fidelity`` and the projections are
  checked outside of the timed function, and the benchmarks no longer print
  per test.
* The benchmarks of projections no longer fail at import with ``CHAIN_SIZE``
  below 8. The benchmarks of the interface of the operators failed with
  ``CHAIN_SIZE=20`` (an error, and then the process was killed for lack of
  memory): the ``qutip operator`` of ``test.helper`` is a dense block over the
  whole chain, and ``to_qutip`` of an operator that acts on sites outside the
  block returns an operator over the block and those sites. The family was
  replaced by a dense block of four sites, and ``to_qutip_block`` is measured
  only for the operators that act on at most four sites (checked by a test).
* The benchmarks no longer modify the dictionaries of ``test.helper`` (``expect``
  replaced the ``mixture`` state and added observables when ``BENCHMARKS`` was
  set), the inputs are built the first time that a test uses them (collecting
  the projections with ``CHAIN_SIZE=20`` takes 20 s instead of more than 50 s,
  and ``gram`` 3 s less), and each round receives copies (``cold``), so they
  measure the computation and not the caches that the objects fill (the first
  call of ``project_operator_to_n_body`` was up to 1.8 times slower than the
  following ones). The scalar products of ``test_gram_benchmarks.py`` are built
  only if ``BENCHMARKS`` is set.
* Names. The identifiers are names, not positions (before, ``basis44``,
  ``op10``, ``sigma0319``). The tests are called ``test_<function>_benchmark``
  (``test_benchmark_expect`` is ``test_expect_benchmark``,
  ``test_benchmark_nbody_projection`` is ``test_nbody_projection_benchmark``,
  ``test_fidelity`` is ``test_fidelity_benchmark``, and the tests of
  ``test_dense_benchmarks.py`` and ``test_projections_benchmarks.py`` follow).
  The modules are called ``test_<subject>_benchmarks.py``: ``test_gram.py`` is
  ``test_gram_benchmarks.py`` (it only has benchmarks), and
  ``test_expect_benchmark.py`` and ``test_projections_benchmark.py`` have the
  plural.
* Tests that check results on large systems and do not time anything are not
  benchmarks: ``test/meanfield/test_symmetry_breaking_benchmarks.py`` is now
  ``test_symmetry_breaking_large.py`` and its tests lost the ``benchmark``
  prefix, and the docstrings of ``test_chiral_three_body.py`` and
  ``test_variational_mf_paper.py`` no longer call them benchmarks. The three
  are still enabled by ``BENCHMARKS=1``, and their output directory is still
  ``benchmark_results`` (``tools/plot_variational_mf_paper.py`` reads it).

New benchmarks
~~~~~~~~~~~~~~

The times are for one call with ``CHAIN_SIZE=20``, unless said otherwise.

* **operators** (``make benchmark-operators``,
  ``test_operator_methods_benchmarks.py``): ``simplify``, ``partial_trace``,
  ``reduce``, ``tr``, ``dag``, ``to_qutip`` on a block, ``+`` and ``*``, over the
  main families of operators, on fresh copies. The quadratic forms are expensive
  (about 0.5 s for ``simplify`` and 1.1 s for ``*`` with ``CHAIN_SIZE=10``). The
  combinations that take less than 3 microseconds are left out. The set takes
  2 min 18 s in a desktop with 6 cores, most of it ``simplify`` and ``*`` of the
  quadratic forms.
* **orthogonalize** (``test_orthogonalize_benchmarks.py``):
  ``orthogonalize_basis_gs`` (the default method), ``_cholesky`` and ``_svd``,
  ``build_hermitian_basis`` and ``operator_components``, over the local
  operators and over a two-body basis of six sites (so that they do not grow
  with the chain), with the covariance and the Hilbert-Schmidt scalar products.
  With ``CHAIN_SIZE=10`` the symmetric method (``_svd``) took 6.6 s on 81
  two-body operators with the covariance scalar product, 12 times the Cholesky
  one.
* **covariance** (``test_covariance_benchmarks.py``): the fast kernel
  (``fast_cov_prod_sp``) and the general implementation, relative to a product
  Gibbs state and to a mixture of product states, over the total ``Sx``, the
  Hamiltonian, its square (210 terms) and sums of dense blocks of three and five
  sites. ``test_covariance_paths_agree`` checks that both implementations give
  the same value. The kernel takes 5 ms for the Hamiltonian (the general one,
  27 ms) and 0.22 s for its square; for the total ``Sx`` the general
  implementation (0.7 ms) is faster than the kernel (1.7 ms).
* **pauli** (``test/pauli/test_pauli_benchmarks.py``): the arithmetic of
  ``PauliSumOperator`` (``mul``, ``commutator``, ``anticommutator``, ``add``),
  ``partial_trace``, ``expect_product`` and ``to_qutip`` on a block; the
  products and commutators of ``PauliStringOperator`` and ``tensor_product``
  (applied to lists of 1000 pairs, since each takes a few microseconds); and the
  simplification of a mixed sum. The product of two sums of 1500 strings takes
  0.3 s; the rest of the operations on sums take less than 10 ms. ``simplify``,
  ``dag`` and ``tr`` of a sum are not measured (less than 0.1 ms), nor is
  ``norm`` (the dense norm of the whole system).
* **evolution** (``test/evolution/test_evolution_benchmarks.py``):
  ``series_evolution``, ``compute_mean_field_state``, ``update_basis`` and
  ``adaptive_maxent_evolution`` (single basis with first-order evolution, and
  adaptive bases with memory), for a polarized generator and for a local
  perturbation, with bases of order 2 and 3. The Hamiltonian has a field along
  ``z``: with the isotropic Heisenberg Hamiltonian alone ``Sx_total`` is
  conserved and the polarized state does not evolve
  (``test_evolution_inputs_are_not_trivial`` checks it). One call takes from
  0.04 s to 5.7 s (adaptive solver with memory and order 3 from the local
  perturbation); the cost hardly depends on the chain.
* **correlations** (``test/correlations/test_correlations_benchmarks.py``):
  ``reduced_state``, ``negativity``, ``log_negativity``, ``mutual_information``,
  ``entanglement_entropy``, ``concurrence``, ``entanglement_of_formation`` and
  ``pairwise`` (over the edges and over all the pairs), on a product state, on a
  mixture of product states and on an exactly reduced Gibbs state of eight sites,
  with subsystems of up to five sites (dense states of dimension ``4**k``).
  ``negativity``, ``log_negativity`` and ``mutual_information`` return zero on a
  product state without computing anything, so they are not measured on it
  (``test_dense_path_cases_are_not_product_states``). One call takes less than
  0.5 s.
* **io** (``test/io/test_io_benchmarks.py``): ``save_operators`` and
  ``load_operators`` for a scalar, the Hamiltonian, its square, a sum of 1500
  Pauli strings, a sum of dense blocks, a product state and a mixture;
  ``Simulation.save_hdf5`` and ``Simulation.load`` for a simulation with
  twenty-one stored states; and ``write_system`` and ``read_system`` alone.
  Saving takes from 2 ms to 0.15 s, and loading from 2 ms (a system alone) to
  0.28 s (the square of the Hamiltonian). Before the lazy evaluation of the
  global operators (see *Changes*), loading took at least 0.26 s whatever the
  file contained.
* **gaussian** (``test/gaussian/test_gaussian_benchmarks.py``):
  ``bogoliubov_transformation`` (stable form), ``bogoliubov_reduced`` (form with
  a zero mode), ``build_boson_system_from_quadratic_form``,
  ``build_boson_system_from_correlations``, and ``covariance_matrix``,
  ``entropy`` and ``negativity`` of subsets of modes, on harmonic chains of 16,
  64 and 256 modes (independent of ``CHAIN_SIZE``). With 256 modes the
  transformation takes 0.27 s, building the state from the quadratic form 0.52 s
  (the checks of the structure of the matrix and the contractions cost as much as
  the transformation), and removing a zero mode 0.75 s, 2.8 times the
  transformation of a stable form. The negativity of two subsets of 64 modes
  takes 50 ms.
* **models** (``test/models/test_model_benchmarks.py``): ``build_system``, the
  first evaluation of the global operator ``Hamiltonian`` of a system that has
  not evaluated it, and the construction of a subsystem of six sites with its
  Hamiltonian, for a Heisenberg chain of twenty sites, a 4x4 square lattice, a
  chain with next-nearest-neighbor couplings and ten sites of the Hubbard model
  (twenty qubits, independent of ``CHAIN_SIZE``). Before the lazy evaluation
  (see *Changes*), building a system took between 0.14 s (Hubbard) and 0.45 s
  (next-nearest neighbors), almost all of it the evaluation of the bond terms
  (``bond_operator`` → ``simplify_qutip_sums``).
* **meanfield** (``test/meanfield/test_meanfield_benchmarks.py``):
  ``self_consistent_mf``, ``self_consistent_project_meanfield``,
  ``variational_quadratic_mfa`` with 0, 1 and 4 fields, ``compute_free_energy``,
  ``compute_variance`` and ``gibbs_meanfield_partial_trace`` (with
  ``max_exact_sites=0``, keeping 2 and ``CHAIN_SIZE // 2`` sites), for the
  Heisenberg chain with fields along ``z`` and ``x`` (the isotropic chain alone
  has the maximally mixed state as mean field state;
  ``test_meanfield_inputs_are_not_trivial`` checks that the state is polarized and
  that the optimization with fields does not raise the free energy). The
  self-consistent searches take 0.13 s and 0.33 s, the variational mean field
  0.15 s, 0.26 s and 0.54 s, and the reduction of a Gibbs state 0.9 s (2 sites)
  and 2.6 s (10 sites): it calls ``variational_quadratic_mfa``, whose optimizer
  (BFGS) estimates the gradient by finite differences, which takes most of the
  time (84 evaluations of the free energy in the profile). An analytic gradient
  would be the first thing to try to speed it up.
  ``test_chiral_variational_quadratic_mfa_benchmark`` measures the variational
  mean field (0 and 2 fields) of a generator with three-body terms: the
  ``chiral spin`` model (Heisenberg plus the scalar chirality of each triangle)
  on a triangular strip of 8 cells, 16 sites (0.24 s and 0.46 s), independent of
  ``CHAIN_SIZE``.


Bug fixes
+++++++++

* The operator implementation of ``variational_quadratic_mfa`` (blocks of more
  than 6 sites and unknown operator types) truncated the modes a second time,
  using the weights normalized with the norm of each generator, which are not
  degenerate inside a multiplet. With ``numfields=4`` or ``6`` it used 4 or 6
  modes in a Heisenberg chain where the implementation with arrays uses 9. It
  keeps now the modes selected by the weights of the quadratic form, so both
  implementations use the same ones.
* ``variational_quadratic_mfa`` extends ``numfields`` to include the modes of
  the quadratic form whose weight is degenerate with the last one kept (weights
  that differ by less than a relative ``1e-8``), as its documentation said. Before,
  both implementations truncated to ``numfields`` modes, so that in models with
  SU(2) symmetry a multiplet was split in an arbitrary way that depended on the
  diagonalizer, and the result was not reproducible between platforms. With
  ``numfields=1`` the optimization now has the three fields of the lowest spin
  triplet, and ``numfields=6`` may give 9 fields in a chain. The extra fields
  increase the time of the call by 15-45% in the benchmark generators (about
  1 ms in a call of 3-9 ms). ``build_quadratic_form_from_operator`` and
  ``decompose_matrix`` accept ``extend_degenerate=True`` to do the same
  (the default keeps the truncation to ``count``), and
  ``reduced_quadratic_form_operator`` compares the weights with a tolerance
  instead of exactly. The default value of ``numfields`` is documented
  correctly (6).
* The labels ``"SX"``, ``"SY"`` and ``"SZ"`` (and the lowercase ones) of
  ``PauliStringOperator`` were aliases of ``"X"``, ``"Y"`` and ``"Z"``, so they
  gave the Pauli matrices instead of the spin operators ``Sx``, ``Sy`` and
  ``Sz`` of the models (without the factor 1/2 and, for ``Sy`` and ``Sz``,
  with the opposite sign, because the basis of the sites is ``(down, up)``).
  They now stand for ``Sx = X/2``, ``Sy = -Y/2`` and ``Sz = -Z/2``, as the
  site operators of the library
  (``test/pauli/test_pauli_spin_labels.py``).
* The ``Sy`` site operator of ``qalma/lib/models.xml`` had the wrong sign
  (``Sy = +i/2 (S+ - S-)``), so the spin operators satisfied
  ``[Sx, Sy] = -i Sz`` instead of ``[Sx, Sy] = i Sz``. It is now
  ``Sy = (S+ - S-)/(2i)``, which gives the su(2) algebra and ``S+- = Sx +- i Sy``
  (``test/test_spin_algebra.py``). Results that are odd in ``Sy`` (for
  instance the expectation value of a chiral term ``Sx*(Sy*Sz - Sz*Sy)``)
  change sign with respect to previous versions.
* ``compute_t_score`` raised an ``AssertionError`` when ``_f_exact`` was not
  given: the default value was ``+log Z`` while the function (and its tests)
  use the free energy ``-log Z``, as ``f_mf`` is the variational free energy.
  The default is now ``-log Z`` and the docstring describes the convention.
* ``ProductDensityOperator * ProductDensityOperator`` multiplied the factors
  of the first state in place (``*=`` on a shallow copy of the arrays), and
  element by element instead of as matrices. It was hidden because the
  ``__mul__`` of the class delegated the product to ``ProductOperator``; it is
  now computed with ``@`` without modifying the operands.
* ``MixtureDensityOperator.to_qutip`` and ``expect`` divide by the sum of the
  weights of the terms, so the state is always normalized. Before, they
  returned ``sum_k w_k rho_k``: ``rho + rho`` had trace 2 (``tr()`` and
  ``to_qutip_operator`` already gave 1), unlike the states of a single term.
* ``GibbsDensityOperator * number`` and ``state + state`` built the new state
  declaring that its generator was already normalized, even when the original
  had not been normalized yet. If ``to_qutip`` had not been called on the
  original before, the new state returned ``exp(-K)`` without dividing by
  ``Z`` (trace 24 instead of 1 in the tests), so the result depended on the
  order of the calls. The copies now keep the normalization state, and the
  free energy, of the original (``GibbsDensityOperator._with_prefactor``).
* ``number * QuadraticFormOperator`` did not scale the quadratic part (only
  the linear term and the offset), so ``2 * Q`` was wrong. The other products
  (``Q * number``, with ``ScalarOperator``) were correct.
* ``to_qutip(block)`` raises ``KeyError``, with the names that are not sites
  of the system, in all the operators and states. Before, ``ProductOperator``
  (and the sums of products) ignored them without any warning, so a mistyped
  site name returned a matrix with fewer factors than asked;
  ``GibbsDensityOperator`` raised an ``AssertionError`` (that disappears with
  ``python -O``) or a ``KeyError`` depending on the block; and the others raised
  a ``KeyError`` with the name alone. The check is
  ``qalma.operators.utils.check_block_sites``, and
  ``test/test_to_qutip_block.py`` checks the same contract (unknown sites and
  the order of the factors) for every class.
* ``QALMA_ALLTESTS`` and ``QALMA_HEAVY_LOWLEVELTESTS`` of the test suite
  were read in five different ways, and several of them were wrong:
  ``QALMA_HEAVY_LOWLEVELTESTS=0`` ran the heavy tests (any non-empty string
  was true); ``QALMA_ALLTESTS=false``, ``off`` or the empty string enabled the
  slow tests in ``test/helper.py`` and ``test/states/test_projections.py``;
  and with the variable unset, ``test/models/test_generic.py`` and
  ``test/models/test_graphs.py`` ran their slow tests, the others did not. All
  of them use now ``test/env_flags.py`` (the same rule as ``BENCHMARKS``): ``0``,
  ``false``, ``no``, ``off`` and the empty string switch a flag off, any other
  value switches it on, and an unset variable is off. The CI sets
  ``QALMA_ALLTESTS=1``, so it is not affected; a plain ``pytest test`` skips
  now those two slow tests.
* The n-body projection of a dense block (``BlockOperator``) relative to a
  state that is not a product state (for instance, an exact
  ``GibbsDensityOperator``) failed with an ``AttributeError``, for any
  ``n_max``. The projection relative to such a state is now the projection
  relative to the product of its single-site marginals, as for products.
* The two-body projection of a ``QuadraticFormOperator`` rebuilt the
  quadratic form with its offset unprojected, so a three-body offset survived
  ``n_body_projection(q, 2, sigma)``.
* ``self_consistent_project_meanfield`` ignored its ``proj_func`` argument, and
  so did ``project_meanfield``, which passes it along.
* The RPA correction was silently skipped when the mean field of the
  environment makes the boundary terms project to zero (for instance, an
  exactly vanishing magnetization in the saturated paramagnetic phase of the
  transverse-field Ising model): ``gibbs_meanfield_generator`` reported
  ``has_boundary=False`` after discarding the projected terms, although the
  subsystem is still coupled to the environment through the fluctuations. The
  reduced state was then the mean-field one, and the result jumped to the RPA
  one as soon as the magnetization was above the tolerance (about
  ``1e-15``). ``has_boundary`` now refers to the terms of the generator before
  the projection.
* The RPA failed with ``KeyError`` (a site name) when a site of the structure
  had no local mean-field generator: all the terms of the generator that reach
  it project to zero with the mean-field state, as for the sites at the end of
  the support of an evolved generator in models with a symmetry that makes the
  mean values vanish (for instance, a local ``Sz`` perturbation of an XX
  chain). Its local state is maximally mixed, and that is the spectrum that
  :meth:`~qalma.meanfield.rpa.rpa_structure.RPAStructure.local_spectrum` now
  returns.
* The RPA failed with ``IndexError: too many indices for array`` when a site
  of the mean-field structure had an empty local basis, which happens when the
  generator reaches the site only through terms below the tolerance (for
  instance, the far end of a chain at the end of an evolution that started
  from a local perturbation). ``local_boson_modes`` now returns no bosons for
  a site without fluctuation operators.
* The local basis of quadratic forms (``orthonormal_hs_local_basis``, used by
  :func:`~qalma.operators.quadratic.build_quadratic_form_from_operator`, the
  variational mean field and the RPA) could contain non-Hermitian elements,
  which made ``QuadraticFormOperator`` fail with "Basis operator ... is not
  Hermitian" when evaluating expectation values of correlated Gibbs states
  with more than eight sites. Gram-Schmidt used the complex round-off of the
  Hilbert-Schmidt products, and normalizing nearly dependent residuals turned
  that round-off into spurious, non-Hermitian directions (61 basis elements
  for a chain of ten spins 1/2, which admits at most 30); in addition,
  ``Qobj.dag()`` trusts a possibly stale ``isherm`` flag. The basis is now
  built with dense arrays, with real Gram-Schmidt coefficients, Hermitian
  residuals and a relative tolerance for linear dependence.
* ``matrix_to_wolfram`` (and ``operator_to_wolfram`` for matrices) exported
  only the first row of the matrix.
* ``fetch_kubo_scalar_product`` and
  ``fetch_kubo_integral_representation_scalar_product`` failed for every
  input. In addition, the spectral version lost precision for almost
  degenerate eigenvalues, and the integral version used ``p1`` where it
  should have used ``p2`` in the integrand, so it did not compute the
  Kubo-Mori-Bogoliubov scalar product.
* ``draw_operator`` also drew a spurious line for operators acting on a single
  site.
* ``build_hermitian_basis`` failed with ``ValueError`` when the basis contained
  null operators. They are now filtered out.
* ``self_consistent_mf`` (and the variational mean field that uses it)
  logged spurious convergence failures and reported wrong diagnostics. The
  convergence criterion was an absolute tolerance on the free energy
  (``QALMA_TOLERANCE``), which cannot be met when ``|F|`` is large (the
  rounding noise is one unit in the last place, ``~1e-12`` for
  ``|F| ~ 5000``, as in a low temperature state of a few dozen sites): it is
  now relative, ``QALMA_TOLERANCE * max(1, |F|)``. The warning printed
  ``Last Delta S_rel= 0.0`` whenever ``max_steps`` was exhausted and counted
  one step less than the done ones; it now gives the number of steps and the
  last change of the free energy, and tells apart the case in which the free
  energy increases. ``max_steps=0`` raised ``UnboundLocalError`` and now
  returns the initial state.
* ``operator_to_wolfram`` exported the local and product operators of systems
  with more than 10 sites with the factors of the ``KroneckerProduct`` sorted
  alphabetically by site name (``1[10]`` before ``1[2]``), instead of in the
  order of the sites of the system.
* ``draw_operator`` failed with ``IndexError`` for operators that act on no
  site, like scalars.
* ``compute_dagger`` failed with ``AttributeError`` for Python complex numbers
  with a non-zero imaginary part: ``complex`` has no ``conj`` method.
* The RPA was wrong for states with a local gap ``beta * Delta`` above
  ``~690``, and became unstable (``Unstable RPA``) at low enough temperature.
  The local populations, ``exp(-beta * Delta)``, were clipped at ``1e-300`` and
  the gaps ``ln(p_i/p_j)`` that give the frequencies of the bosonic modes and
  the Kubo-Mori susceptibilities saturated at ``ln(1e300)``: the static
  susceptibility stopped decreasing as ``1/beta`` and ``1 + chi0 M`` lost its
  positivity. The gaps are now computed from the logarithms of the
  populations (``RPAStructure.local_log_populations``, and the optional
  ``log_populations`` of ``local_boson_modes`` and
  ``kubo_mori_susceptibility``). The adaptive imaginary-time quadrature of the
  dynamical RPA now starts with enough nodes to resolve the largest
  frequency, since two coarse quadratures can agree on missing the same
  sharp features of the kernel.
* The reduced state of the dynamical RPA drifted with the temperature even
  for a gapped state (``~7e-4`` between ``beta = 1000`` and ``2000`` in a
  3x3 ladder, growing as ``beta``). The populations that the coupling with the
  environment admixes into the excited levels were dressed with the diagonal
  of the secular generator, while its exponential uses its eigenvalues; the
  level repulsion that separates them is of fourth order in the coupling but
  grows as ``beta``. They are now dressed with the eigenvalues, and the
  low-temperature limit is reached (and stays) as the state becomes gapped.
* The 2-body projection of a product operator (``n_body_projection`` and
  ``project_operator_to_n_body`` with ``n_max=2``) failed with an
  ``AttributeError`` if the reference state was not a product state (for
  instance, an exact ``GibbsDensityOperator``): the fast path of
  ``_project_product_operator_recursive`` assumed the local states of a product
  state. It is used only for ``ProductDensityOperator``; the other states use
  the general approach, as for ``n_max`` 1 and 3.

Changes
+++++++

* ``find_linearly_independent_rows`` (used to remove the linearly dependent
  elements of a basis from its Gram matrix) uses by default a tolerance
  relative to the scale of the matrix, ``QALMA_TOLERANCE`` times the largest
  norm of a column, instead of the absolute ``QALMA_TOLERANCE``. A Gram matrix
  with entries of order 10 has round-off errors of order ``1e-14``, so the
  result depended on the BLAS in use (it failed on macOS), and now it does not
  change when the matrix is multiplied by a number. The function accepts an
  empty matrix (no independent rows) and null or negative diagonal elements;
  an explicit ``tol`` is an absolute threshold. The return type annotation of
  ``qalma.scalarprod.gram`` functions is ``Tuple[int, ...]``.
* The covariance scalar product (``fetch_covar_scalar_product``) accepts
  ``qutip.Qobj`` operands, as the Kubo-Mori-Bogoliubov and the
  Hilbert-Schmidt ones do. If any operand is a ``Qobj`` acting on all the
  sites of the system, the other operand and the reference state are converted
  to ``Qobj`` and the product ``1/2 Tr(sigma {A^dag, B})`` is computed with
  dense matrices. Before, it failed with ``AttributeError: 'Qobj' object has no
  attribute 'simplify'``. A ``Qobj`` with other dimensions raises
  ``ValueError``.
* The multiplication of a ``ProductDensityOperator`` by numbers is implemented
  only through the registered handlers: the ``__mul__`` and ``__rmul__``
  methods of the class, that shadowed them, were removed. As a consequence,
  ``2 * rho``, ``rho * np.int64(3)`` and ``(2 + 0j) * rho`` return a
  ``ProductDensityOperator`` with that weight (as the float ones), instead of a
  ``ProductOperator``, and ``2 * rho_1 + 3 * rho_2`` is a ``MixtureDensityOperator``.
* The arithmetic of ``QuadraticFormOperator`` is implemented only through the
  operator dispatch tables (``qalma/operators/register_ops/quadratic.py``).
  The ``__add__`` and ``__mul__`` methods of the class, which duplicated
  (and shadowed) the registered handlers, were removed, and ``Q + Q`` and
  ``Q * Q`` have their own handlers. ``Q * number`` now returns a
  ``QuadraticFormOperator`` also for integer factors, instead of a
  ``SumOperator``.
* The global operators of a ``SystemDescriptor`` are evaluated when they are
  requested, not when the system is built, copied or loaded from a file.
  ``global_operator(name)`` evaluates only ``name`` (and the conserved
  quantities of the model, which are cheap), instead of all the operators of
  the model; reading ``system.operators["global_operators"]`` as a whole
  (looking up a key, iterating) still evaluates all of them. Building a system
  takes 4 ms instead of 0.26 s to 0.45 s for the spin models (47 ms instead of
  0.14 s for the Hubbard chain), the first ``Hamiltonian`` takes half as long
  as before, and ``load_operators`` and ``Simulation.load`` no longer pay for
  the operators of the model (2 ms instead of 0.26 s for a system alone). A
  description of the model that cannot be evaluated (a crafted file, for
  instance) is now reported when its operator is first requested, not when the
  system is loaded; no code is run in either case. An operator that cannot be
  evaluated is no longer removed from ``system.spec["model"].global_ops``
  (the model is shared, so its content depended on when the operators were
  evaluated, and a system could differ from its copies); the system
  remembers it and ``global_operator`` returns ``None``. The tests
  ``test_lazy_global_operators.py`` check what the system evaluates and that
  each operator is the same as with the full evaluation.
* The variational mean field (``variational_quadratic_mfa`` and
  ``symmetry_breaking_mfa``) evaluates the free energy of the trial states
  and its analytic gradient with arrays, instead of building the states with
  the operator algebra and estimating the gradient by finite differences. The
  new module ``qalma.meanfield.product_kernel`` (class ``ProductStateKernel``)
  also provides the Hessian of the free energy and the Kubo-Mori covariance.
  On spin chains of 8 and 32 sites with three fields, the minimization is
  about 50 and 140 times faster, and the whole call about 4 and 5 times (the
  self-consistent refinement is not changed). The results coincide with the
  previous ones up to the tolerance of the optimizer. Hamiltonians with
  operators that the kernel does not support use the previous evaluation, and
  the choice is logged at ``INFO`` level.
  The ``method`` of the optimizer receives the gradient and, if it uses it,
  the Hessian, and no longer receives derivatives that it does not use.
* ``self_consistent_mf`` and ``variational_quadratic_mfa`` run all their
  stages with arrays, not only the optimization: the self-consistent step (the
  one-body projection of the Hamiltonian relative to the state), the
  projection of the Hamiltonian to a quadratic form relative to the reference
  state, the choice of the generators of the family and the free energies. The
  new methods of ``ProductStateKernel`` are ``free_energy_of_states``,
  ``self_consistent_update``, ``quadratic_form``, ``reference_generators``,
  ``gibbs_states`` and ``with_generators``. The free energy of the
  self-consistent loop equals the previous one to ``1e-12``, and the loop is
  about 85 times faster. In a call of ``variational_quadratic_mfa`` with three
  fields, on spin chains of 8 and 16 sites, the whole call is about 40 and 60
  times faster than with the operator algebra. The public functions that
  build quadratic forms from operators (``build_quadratic_form_from_operator``)
  are not changed. Hamiltonians with operators that the kernel does not
  support, and reference states that are not product states with unit weight,
  use the previous implementation. When the quadratic form has degenerate
  multiplets (for instance, with SU(2) symmetry) and ``numfields`` cuts one of
  them, the generators that are kept are arbitrary, and so they can differ
  from those of the previous implementation; the free energy is still a bound
  from above of the exact one.
* ``variational_quadratic_mfa`` is never worse than its reference state. The
  free energy that a candidate has to improve starts with that of the
  reference state, which is the maximally mixed state if ``sigma_ref`` is
  ``None``, and the reference state is returned if no candidate improves on
  it. Before, the first candidate was accepted without being compared, and in
  the chiral three-body model with three cells the result was above the mixed
  state (by about ``1.5e-2``), which is a fixed point of the self-consistent
  loop.
* ``self_consistent_mf`` (and so ``variational_quadratic_mfa``) damps the
  self-consistent step when the free energy does not decrease: the new
  generators are ``K + alpha (h - K)``, with the largest ``alpha = 2**-k``
  that satisfies the Armijo condition, and the step may grow again in the next
  iteration. The direction ``h - K`` (``h`` is the mean-field operator) is a
  descent direction, so the free energy decreases at every step. A full step
  does not always decrease it: in the chiral three-body model with three
  cells, a full step from the maximally mixed state raises ``F`` from
  ``-4.1589`` to ``-4.1442``, and the loop stopped at the mixed state. Now it
  reaches ``F = -4.2345``, the best product state found with unrestricted local
  generators. In the cases where the full step decreases the free energy
  (the spin chains) the steps and the results are the same. The step uses
  ``ProductStateKernel.self_consistent_search``; the implementation through
  operators (used if the Hamiltonian has operators that the kernel does not
  support) takes full steps.
* ``orthogonalize_basis_cholesky`` raises ``numpy.linalg.LinAlgError`` if the
  operators are linearly dependent, as ``orthogonalize_basis_svd`` does. It
  used to return an empty list or a single operator.
* ``orthogonalize_basis_gs``, ``orthogonalize_basis_cholesky`` and
  ``orthogonalize_basis_svd`` are no longer exported by ``qalma.scalarprod``.
  They remain available in ``qalma.scalarprod.orthogonalize``.
* ``matrix_to_wolfram`` exports integers as WL integers, and complex scalars
  with ``I``. Invalid inputs raise ``TypeError`` (not a number or array of
  numbers) or ``ValueError`` (an array that is not a matrix), instead of
  ``AssertionError``.
* ``convex_fit_derivative`` returns the derivatives in the order of the input
  data, instead of sorted by ``x``.
* ``qalma.projections.nbody.n_body_product_projection`` and
  ``n_body_qutip_projection`` were removed: they only called the private
  ``_project_product_operator_recursive`` and ``_project_qutip_operator_recursive``,
  were not exported, and nothing used them.
* The n-body projections have one implementation per kind of term (see
  ``qalma.projections.nbody``): a product operator is expanded in its local
  fluctuations (with the closed formula for ``n_max=1``), and a dense block is
  reduced by inclusion-exclusion over its partial traces, for every ``n_max``.
  A reference state that is not a product state is replaced, once per call,
  by the product of its single-site marginals. The Schmidt recursion over
  dense blocks and the recursion over the factors of products were removed,
  along with ``_project_*_combinatorial``, ``_project_*_recursive``,
  ``_project_qutip_operator_to_one_body``, ``one_body_qutip_projection`` and
  ``one_body_product_projection`` (private or not exported). Measured on one
  core, ``n_body_projection`` is 3 to 7 times faster for the one-body
  projection of dense blocks of 5 to 7 sites relative to a product state, and
  about 2 times faster for products with ``n_max >= 4``; the other cases
  already used these routes. ``project_operator_to_n_body`` used the Schmidt
  recursion, 40 to 350 times slower for ``n_max >= 2`` and 5 to 7 sites. The
  projection of a dense block relative to an exact Gibbs state no longer
  expands it into products (60 times faster for four sites).
  ``schmidt_dec_rest_last_qutip_operator`` stays in
  ``qalma.qutip_tools``: ``BlockOperator.as_sum_of_products`` uses it.
* In the projection of dense blocks, the maximally mixed sites (``sigma=None``,
  or a site whose state is the identity over its dimension) are reduced by a
  partial trace instead of a contraction through BLAS. For the small blocks of
  a projected Hamiltonian the BLAS call overhead dominates and depends on the
  library and the CPU (a 12% regression with MKL on a CPU without AVX2); with
  the partial trace, the one-body projection of ``H^2`` (``L=20``) relative to
  the maximally mixed state is about 30% faster than in 0.9.1.
* Sums are projected through arrays (``qalma.projections._dense_route``,
  following ``ProductStateKernel``): the dense blocks and the products of up
  to seven factors are collected as tensors keyed by their support, projected
  in batches of terms with the same dimensions, and accumulated by support;
  the operators of the result are built once, already simplified. The
  reductions of a tensor share their partial traces (depth-first, pruned to
  the subsets that lead to at most ``n`` sites), so their cost no longer grows
  with the number of subsets. Measured on one core against the previous
  version: the projection of ``H^2`` is 6 to 10 times faster for ``L=16`` and
  9 to 16 times faster for ``L=64`` (``n=1, 2``); a dense block of 8 to 10
  sites is 2.5 to 17 times faster; blocks of 2 to 4 sites take the same time.
  The projection of a Hermitian operator is symmetrized, to remove rounding
  errors.
* Operators of a type without a specific n-body projection are projected
  through their dense block, instead of raising ``TypeError``.
* ``project_operator_to_n_body`` was removed: ``n_body_projection`` computes
  the same projection. ``project_meanfield`` uses ``n_body_projection`` by
  default. The dashboard case that measured it was removed.
* ``project_k_to_sep`` and ``estimate_log_of_partial_trace`` were removed from
  ``qalma.projections``: nothing used or tested them, and they only worked for
  spin-1/2 sites.

Documentation
+++++++++++++

* The API reference documents the public functions that were missing:
  ``dynamic_generator_correction`` (and its tolerances) of the dynamic RPA,
  ``has_pauli_terms`` and ``simplify_pauli_sum`` (``qalma.operators.pauli_simplify``)
  and the helpers of ``qalma.operators.utils``. The user guide says that the
  covariance scalar product accepts ``qutip.Qobj``, and describes how
  ``numfields`` is extended to complete degenerate multiplets.
* The examples of the docstrings of ``variational_free_energy``,
  ``symmetry_breaking_mfa``, ``compute_t_score``, ``compute_variance``,
  ``PauliStringOperator`` and ``project_time_reversal`` are self-contained and
  run. Before, they used undefined names, and the second example of
  ``compute_t_score`` built a product state from a two-body operator.
  ``test/test_doctests.py`` runs them.
* New section "Threads of the linear algebra library" in
  ``docs/user/configuration.rst``: the threads of all the BLAS libraries add
  up, and the total should not exceed the physical cores.
* The docstring of ``n_body_projection`` states its convention for reference
  states that are not product states: for ``n_max>=1`` the projection is
  relative to the product of the single-site marginals, and for ``n_max=0``
  it is the expectation value in the state itself (the two agree for product
  states). It points to ``OperatorBasis.project_onto`` for the orthogonal
  projection relative to a correlated state.
* New pages of the user guide: *Scalar products and operator bases*, and
  *Utilities: export, drawing and fits*.
* The docstring of ``Operator.to_qutip`` describes the ``block``: the result covers
  the block and then the sites where the operator acts that are not in it, so the
  Qutip objects of several operators converted with the same block can be added and
  multiplied if the block contains all their sites. A test checks it for the main
  classes of operators. If the block does not contain them, each class adds its own
  sites in its own order, and objects with the same dimensions can represent
  different sites.
* The docstrings of the Kubo-Mori-Bogoliubov and Hilbert-Schmidt scalar
  products, of ``orthogonalize_basis`` and the functions of its module, and of
  the functions of ``qalma.utils`` document their parameters, return values
  and exceptions. The docstring of the Gram-Schmidt orthogonalization
  described a check of the orthogonality and an ``AssertionError`` that it
  does not perform; ``tol`` is the threshold to discard null and dependent
  operators.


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
  an explicit ordering of the sites along the chain.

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
