.. _spa:

Static path approximation (SPA and SPA+RPA)
===========================================

.. contents::
   :depth: 2
   :local:

Overview
--------

.. note::

   The static path approximation is experimental: its interface may change in
   future releases.

The module :mod:`qalma.spa` evaluates the partition function, the
thermodynamics and the expectation values of a Hamiltonian with terms of one
and two sites, without diagonalizing it. Writing the interaction as a sum of
squares of collective operators and decoupling each of them with a
Hubbard-Stratonovich field :cite:p:`Stratonovich1957,Hubbard1959`, the
partition function is an integral over the fields of a product of
*single-site* traces. The static path approximation (SPA) keeps only the
static (zero Matsubara frequency) component of the fields. The SPA+RPA
(called CSPA in the literature) multiplies the integrand by the RPA factor of
the remaining dynamical fluctuations
:cite:p:`Canosa2010SPA,Matera2010RPA,MateraThesis`.

For a Hamiltonian

.. math::

   H = c + \sum_i h^0_i - \frac12 \sum_{ab} V_{ab} O_a O_b ,

where :math:`a=(i,\mu)` runs over sites and local operators, and
:math:`V=\sum_\nu v_\nu u_\nu u_\nu^T` is diagonalized, the integrand for the
static fields :math:`x_\nu` of the modes with :math:`v_\nu>0` is

.. math::

   Z \simeq e^{-\beta c}\int \prod_\nu \sqrt{\tfrac{\beta}{2\pi v_\nu}}\,dx_\nu\;
   e^{-\beta\sum_\nu x_\nu^2/2v_\nu}\;
   \prod_i \mathrm{tr}\,e^{-\beta h_i(x)}\; C_{\mathrm{RPA}}(x),

with :math:`h_i(x)=h^0_i-\sum_\nu x_\nu\sum_a u_{a\nu}O_a` restricted to
site :math:`i`, and

.. math::

   C_{\mathrm{RPA}}=\prod_{\alpha>0}
   \frac{\omega_\alpha\sinh(\beta\lambda_\alpha/2)}
        {\lambda_\alpha\sinh(\beta\omega_\alpha/2)},

where :math:`\lambda_\alpha` are the local transition energies and
:math:`\omega_\alpha` the RPA energies at the field :math:`x`. The SPA is
:math:`C_{\mathrm{RPA}}=1`. The RPA factor is valid while
:math:`\omega_\alpha^2+\omega_1^2>0`, with :math:`\omega_1=2\pi/\beta` (that
is, :math:`|\mathrm{Im}\,\beta\omega_\alpha/2|<\pi` for an imaginary energy).
Where it does not hold, ``log_partition`` emits a
:class:`~qalma.spa.results.SPABreakdownWarning` and the result is the saddle point plus
RPA.

When all the modes are kept at their saddle point (no integrated fields) the
SPA+RPA is the RPA of :class:`~qalma.meanfield.rpa.RPAGibbsDensityOperator`:
the SPA adds the integral over the dominant fields.

Entry points
------------

:class:`~qalma.spa.state.SPAGibbsDensityOperator`
   The Gibbs state :math:`e^{-K}/\mathrm{Tr}\,e^{-K}` of a generator
   :math:`K` (for a Hamiltonian, :math:`K=\beta H`). It has the interface of
   the other Gibbs states: ``free_energy``, ``expect``, ``logm``. ``expect``
   accepts operators of one and two sites. ``reduce`` and ``partial_trace``
   give the state of one or two sites (see :ref:`spa-reduced-states`).
   ``to_qutip`` raises ``NotImplementedError``: the approximation gives the
   partition function and its derivatives, not the density matrix of the
   system.

:class:`~qalma.spa.lattice.SPALattice`
   The model itself, at any :math:`\beta`: ``log_partition``,
   ``thermodynamics``, ``expectation`` (one site), ``correlation`` (two
   different sites), the Metropolis ``sample`` of the fields and
   ``sampled_energy``, ``sampled_expectation``, ``sampled_log_partition``. It
   is built with ``from_operator`` (a QALMA operator), ``from_quadratic_form``
   (a :class:`~qalma.operators.quadratic.QuadraticFormOperator`), the
   constructor (local operators and the matrix :math:`V`) or
   ``fully_connected`` (identical sites coupled all with all).

.. code-block:: python

    from qalma.model import build_spin_chain
    from qalma.spa import SPAGibbsDensityOperator, SPALattice

    system = build_spin_chain(8)
    ham = system.global_operator("Hamiltonian")

    # The state, with the interface of the Gibbs states
    state = SPAGibbsDensityOperator(ham / 0.7, numfields=3, points=17)
    print(state.free_energy)
    print(state.expect(ham))

    # The model, at several temperatures
    model = SPALattice.from_operator(ham)
    print(model.thermodynamics(1 / 0.7, numfields=3, points=17)["energy"])

Choosing the fields to integrate
--------------------------------

The cost of the grid is ``points ** numfields``; the integrated fields are the
attractive modes of largest weight (``model.weights`` is sorted). The other
attractive modes and the repulsive modes (:math:`v_\nu<0`) are never
integrated: for each point of the grid their static fields are at the
conditional saddle point, with the Gaussian factor
:math:`\det(1-\beta V\chi)^{-1/2}` of their fluctuations, and they enter the
RPA with their sign. This is the same treatment as the mean field plus RPA,
and it is the one that gives the best energies in the benchmarks below.

* The grid is available up to three fields (``MAX_GRID_FIELDS``). For more,
  ``sample`` and ``sampled_log_partition`` use a Metropolis algorithm with
  parallel chains, whose diagnostic is ``SPASamples.rhat``.
* Integrating *more* fields does not always improve the energy (see the
  benchmarks): it is needed only when the fields that are not integrated stop
  being stable. ``log_partition`` warns in that case, when the modes that are
  not integrated are unstable at zero static field (they order at that
  temperature); the result is then not reliable, and the number of integrated
  fields has to be increased. The warning that the grid is coarser than the
  width of the Gaussian asks for more ``points``.
* ``numfields`` should not cut a *multiplet*, a set of attractive modes of the
  same weight (the three components of a Heisenberg interaction, the bond modes
  of a lattice of clusters, the modes of a momentum shell). Which of the modes
  of the multiplet are integrated is then arbitrary, since it depends on the
  basis that the diagonalization of :math:`V` returns: the result breaks the
  symmetry of the model, and the correlations obtained by differentiating with
  respect to a coupling (``correlation``) can be wrong, because the
  perturbation splits the multiplet and changes the modes that are integrated.
  ``log_partition``, ``saddle_log_partition``, ``sample`` and
  ``sampled_log_partition`` warn in that case and suggest the numbers of
  fields that do not cut it: the whole multiplet (through the Metropolis
  sampling if it has more than three modes) or only the modes of larger
  weight.
* In a fully connected system there is a single set of modes: with one or two
  integrated fields the error of :math:`\ln Z` is already of 0.004 to 0.014
  (XYZ, :math:`N=8`), and the cost is the one of a grid of one or two fields.

Benchmarks
----------

The numbers are for the Heisenberg model of spins :math:`S=1/2`,
:math:`J=1`, with periodic boundary conditions, and compare with the quantum
Monte Carlo (stochastic series expansion) of ALPS (``dirloop_sse``, see
:ref:`alps-run-length` for the run options). The CSPA is the grid of three fields (17 points), and the
energy is per site.

Chain of :math:`L=8` sites (the exact value is the dense diagonalization):

.. list-table::
   :header-rows: 1

   * - :math:`T`
     - ALPS
     - Exact
     - CSPA
     - CSPA - ALPS
   * - 2
     - -0.10036(117)
     - -0.1022
     - -0.0924
     - +0.010
   * - 1
     - -0.20478(13)
     - -0.2047
     - -0.1776
     - +0.027
   * - 0.7
     - -0.27656(15)
     - -0.2766
     - -0.2449
     - +0.032
   * - 0.5
     - -0.34332(12)
     - -0.3432
     - -0.3244
     - +0.019

Chain of :math:`L=16`: the error per site is the same as for :math:`L=8` down
to :math:`T=1` (+0.010, +0.014, +0.017 at :math:`T=2,1.5,1`), which shows that
it is an error of the approximation and not of the size. At :math:`T=0.5` the
three fields are not enough (21 attractive modes of almost equal weight) and
the result is not valid. The one dimensional chain is the hardest case: the
CSPA recovers about 92% of the correlation energy at :math:`T=1`, and
the error grows to 10-15% of the energy at low temperature; integrating all
the attractive fields by Metropolis does not correct it.

Square lattice :math:`4\times4` (torus of 16 sites):

.. list-table::
   :header-rows: 1

   * - :math:`T`
     - ALPS
     - Mean field
     - SPA
     - CSPA
     - CSPA - ALPS
   * - 2
     - -0.20541(16)
     - 0
     - -0.1820
     - -0.1923
     - +0.013
   * - 1.5
     - -0.27786(16)
     - 0
     - -0.2402
     - -0.2618
     - +0.016
   * - 1
     - -0.41843(15)
     - 0
     - -0.3466
     - -0.4042
     - +0.014
   * - 0.7
     - -0.56051(15)
     - -0.3433
     - -0.4470
     - -0.5506
     - +0.010

The relative error of the CSPA is 7%, 6%, 3.4% and 1.8%, against 13% of the
chain at :math:`T=1`; the variational mean field orders only at
:math:`T=0.7`, with an error of 39%. At :math:`T=0.5` the unintegrated modes
of weight 1 order, the warning is emitted and the fields of all the modes
have to be integrated (Metropolis, 15 fields; the energy has an error of
+0.039 per site, 6%).

Against the exact value, for fully connected systems (XYZ with a field,
couplings :math:`(1,0.5,0.2)`), the error of :math:`\ln Z` of the CSPA is
less than 0.01 for :math:`N\ge20` (0.003 at :math:`N=40`), against -0.03 to
-0.93 of the SPA alone, and it decreases as :math:`1/N`.

.. _spa-reduced-states:

Reduced states
--------------

The SPA does not build density matrices, but it gives the expectation values
of the operators of one and two sites. ``reduce`` uses them to reconstruct the
state of one or two sites with the Max-Ent principle
(:mod:`qalma.tomography`): the state that has the expectation values of a set
of operators and is the exponential of a combination of them. The operators
are the ones of the block that are invariant under the symmetries of the state
(:mod:`qalma.projections.invariants`; the conserved components of the spin are
detected from the generator, and ``charges``, ``parities`` and
``time_reversal`` give the others), which are the ones the reduced state can
depend on: for spins :math:`1/2` there is 1 operator of one site and 5 of two
sites under the rotations about :math:`z`, and none of one site and 1 of two
sites under :math:`SU(2)`::

    from qalma.spa import SPAGibbsDensityOperator

    state = SPAGibbsDensityOperator(beta * hamiltonian, numfields=3)
    pair = state.reduce(("1[0]", "1[1]"))      # a GibbsDensityOperator
    pair.to_qutip(("1[0]", "1[1]"))            # its density matrix
    result = state.tomography(("1[0]", "1[1]"))  # multipliers, residual, rank

The reduced state is positive and normalized, it reproduces the expectation
values of the invariant operators with the precision of ``expect`` (and so
the correlations that ``expect`` gives, including their decay and their sign),
and its error is the one of the SPA. Heisenberg ring at :math:`T=1`, 3 fields,
11 points; :math:`\langle S^z_0S^z_j\rangle` of the reduction and exact, and
the trace distance of the two-site state to the exact one:

.. list-table::
   :header-rows: 1

   * - Ring, sites
     - exact
     - ``reduce``
     - trace distance
   * - :math:`N=6`, 0-1
     - -0.0685
     - -0.0596
     - 2.7e-2
   * - :math:`N=6`, 0-2
     - +0.0154
     - +0.0168
     - 4.5e-3
   * - :math:`N=8`, 0-1
     - -0.0682
     - -0.0592
     - 2.7e-2
   * - :math:`N=8`, 0-2
     - +0.0145
     - +0.0137
     - 2.4e-3
   * - :math:`N=8`, 0-3
     - -0.0039
     - -0.0039
     - 1.5e-5

A site in a field (:math:`U(1)`) is reproduced to 2e-3 in trace distance.
The cost is one evaluation of the integral for each operator of the basis
(two for each Hermitian one): about 1 s for a pair of spins :math:`1/2`
with the symmetry :math:`SU(2)` and 6 s with :math:`U(1)` for 3 fields and 11
points.

* If the state is symmetric and the basis is complete, the Max-Ent state is
  the reduced state of the approximation. The SPA state is not exactly
  symmetric (a subset of the fields is integrated, the others are at the saddle
  point), and the reconstruction is then the symmetric state closest to it.
* Three or more sites raise ``NotImplementedError``: the correlations of three
  bodies are not available.

Limits
------

* Only terms of one and two sites. ``expect`` is the derivative of
  :math:`\ln Z` along the observable, so it needs one evaluation of the
  integral for each observable (two for a Hermitian one, four otherwise).
* The RPA is a second order approximation: it breaks down near a critical
  point and at low temperature (warning and saddle point), and in one
  dimension at low temperature the error is systematic.
* The sites that are equivalent (same local Hamiltonian and operators, and
  same rows of the coupling matrix: a fully connected system, or a few kinds of
  sites) are computed once (``equivalent_sites=True``, exact), and the cost
  depends on the number of classes. A fully connected system of 40 spins takes
  0.02 s per :math:`\ln Z` instead of 7.5 s. In a ring, a chain or a lattice
  with translation symmetry every site has its own row of the coupling and
  there is no reduction: the cost grows with the number of sites (about
  :math:`N^2` to :math:`N^3` per point of the grid).

References
----------

The method follows :cite:t:`Canosa2010SPA` and chapter 6 of
:cite:t:`MateraThesis`.
