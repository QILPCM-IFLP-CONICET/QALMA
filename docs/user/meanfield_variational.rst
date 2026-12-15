Variational Mean-Field Approximation
=====================================

.. contents::
   :depth: 2
   :local:

Overview
--------

The variational mean-field approximation finds the product state
:math:`\sigma = \bigotimes_i \rho_i` that minimises the variational free
energy

.. math::

   F[\sigma] = \mathrm{Tr}\bigl[\sigma\,(\beta H + \log\sigma)\bigr]
             = \beta\langle H\rangle_\sigma - S(\sigma),

where :math:`S(\sigma) = -\mathrm{Tr}[\sigma\log\sigma]` is the von
Neumann entropy.  By the Gibbs inequality,
:math:`F[\sigma] \ge F_{\rm exact} = -\log Z` for all states
:math:`\sigma`, with equality only for the exact Gibbs state
:math:`\rho = e^{-\beta H}/Z`. This is the variational principle of
:cite:t:`Bogoliubov1958` (see also :cite:t:`Kuzemsky2015`).

QALMA implements the **quadratic variational mean-field** method
(:func:`~qalma.meanfield.variational.variational_quadratic_mfa`), which parametrises
:math:`H` by a quadratic (two-body) generator and optimises over a family
of auxiliary fields to improve the approximation beyond the plain
self-consistent (SC) solution. The method is the spectral field truncation
of :cite:t:`Bartolome2026`; the self-consistent equations are the fixed point
of the projection onto one-body operators
:cite:p:`PerezMatera2024,Bartolome2026`.

Basic usage
-----------

.. code-block:: python

   from qalma import build_system
   from qalma.meanfield import variational_quadratic_mfa, compute_free_energy

   system = build_system("open chain lattice", "spin", L=8)
   ham = system.global_operator("Hamiltonian")
   beta = 2.0

   # Plain self-consistent solution (numfields=0)
   sigma_sc  = variational_quadratic_mfa(beta * ham, numfields=0,
                                          max_self_consistent_steps=100)

   # Variational solution with 6 auxiliary fields
   sigma_var = variational_quadratic_mfa(beta * ham, numfields=6,
                                          max_self_consistent_steps=30)

   f_sc  = compute_free_energy(sigma_sc,  beta * ham)
   f_var = compute_free_energy(sigma_var, beta * ham)

   print(f"F_sc  = {f_sc:.6f}")   # upper bound on F_exact
   print(f"F_var = {f_var:.6f}")  # tighter upper bound ($\leq$ F_sc)

The variational free energy is non-increasing in ``numfields``: more
auxiliary fields give a tighter upper bound on the exact free energy.

Warm starting
^^^^^^^^^^^^^

When sweeping over ``numfields``, passing the previous solution as
``sigma_ref`` significantly speeds up convergence:

.. code-block:: python

   sigma_ref = sigma_sc
   for nf in [1, 2, 4, 6, 8]:
       sigma_ref = variational_quadratic_mfa(
           beta * ham,
           numfields=nf,
           sigma_ref=sigma_ref,
           max_self_consistent_steps=30,
       )
       f = compute_free_energy(sigma_ref, beta * ham)
       print(f"nf={nf:2d}:  F = {f:.6f}")

Evaluation of the free energy
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The optimization over the auxiliary fields does not build the trial states
with the operator algebra. The data of the problem (the local matrices of the
generators and the terms of the Hamiltonian as dense blocks) are extracted
once into arrays, and the free energy :math:`F`, its gradient and its Hessian
are evaluated with batched ``numpy`` operations on the local matrices
(:class:`~qalma.meanfield.product_kernel.ProductStateKernel`). The gradient is
analytic, :math:`\partial F/\partial\phi_a = \sum_i
\mathrm{Tr}[(K_i - h_i) R_{a,i}]`, where :math:`h_i` is the mean-field
operator of the site :math:`i` and :math:`R_{a,i}` is the Kubo-Mori response
of its local state to the generator. Methods of ``scipy.optimize.minimize``
that use the gradient or the Hessian (``method="BFGS"``, ``"trust-exact"``,
...) receive them.

The other stages of :func:`~qalma.meanfield.variational.variational_quadratic_mfa`
use the same arrays: the projection of the Hamiltonian to a two-body
quadratic form relative to the reference state (a quadratic form in the
traceless Hermitian basis of each site, whose most negative eigenvalues define
the generators), the self-consistent refinement and the free energy of the
candidates. If ``numfields`` cuts a multiplet of degenerate eigenvalues (as in
SU(2) symmetric models, where the weights come in triplets, and in the pairs of
momenta :math:`k` and :math:`-k`), the number of generators is extended to
complete the multiplet, so that the choice does not depend on how the
diagonalizer orders its members. Eigenvalues that differ by less than a
relative ``1e-8`` are considered degenerate. In a Heisenberg chain,
``numfields=1`` uses the three components of the spin and ``numfields=6``
uses nine generators; each call is a little more expensive (a few tenths of a
millisecond in the benchmarks), and the free energy is still an upper bound of
the exact one.

The self-consistent step :math:`K_i \to h_i` of the mean field is not always a
descent step of the free energy. The direction :math:`h_i - K_i` is, so with
arrays the step is damped: the generators are :math:`K_i + \alpha (h_i - K_i)`
that satisfies the Armijo condition, found by quadratic interpolation with the
known slope and refined with the minimizer of the same parabola
(:meth:`~qalma.meanfield.product_kernel.ProductStateKernel.self_consistent_search`),
and the free energy decreases at every step. The refinement also accelerates
the convergence in the spin chains, where the full step already decreases the
free energy.

The kernel flattens local operators, products, blocks of up to six sites,
Pauli strings, Pauli sums and tensor products into dense blocks. Hamiltonians
with other operators, or with larger blocks, are evaluated through the
operator algebra, with full self-consistent steps and more slowly; the choice
is logged at ``INFO`` level.

Convergence diagnostics
------------------------

Variational free energy alone does not tell the full story: a state can
have a low :math:`F[\sigma]` (close to :math:`F_{\rm exact}`) but still
be a poor approximation to the Gibbs state because its fluctuations are
wrong.  QALMA provides two complementary diagnostics.

T-score
^^^^^^^

The **T-score** is the thermal analogue of the V-score of Wu et al. It
measures how much the operator
:math:`\hat{F} = \ln\sigma + \beta H` (the log-ratio between the trial state
and the Gibbs state, up to a constant) fluctuates under :math:`\sigma`,
relative to the free energy that the state gains over the maximally mixed
state:

.. math::

   T_{\rm score}
       = \frac{N\,\operatorname{Var}_\sigma(\hat{F})}
              {(F[\sigma]-F_\infty)^2},
   \qquad
   F_\infty = F[\mathbb{1}/d] = \frac{\operatorname{Tr}[\beta H]}{d} - N\ln q,

where :math:`N` is the number of sites. It vanishes only for
:math:`\sigma=\rho`, is invariant under shifts of the Hamiltonian by a
constant, and for :math:`\beta\to\infty` it becomes the V-score
:math:`N\operatorname{Var}(H)/(E-E_\infty)^2`. **It does not need the exact
free energy**, so it can be used in systems that are far beyond exact
diagonalisation (the cost is that of the expectation values in a product
state):

.. code-block:: python

   from qalma.meanfield import compute_t_score, variational_mfa

   sigma = variational_mfa(beta * ham)
   tscore, mean_F, var_F = compute_t_score(sigma, beta * ham)
   print(f"T-score = {tscore:.4f}")

The T-score has no universal threshold: it is used to rank approximations of
the same model. It is infinite for the maximally mixed state (for which
:math:`F=F_\infty`). With :math:`x=\operatorname{Var}/(2|F-F_\infty|)`, the
fraction of the gap :math:`F_\infty - F_{\rm exact}` that is still missing is
approximately :math:`x/(1+x)`; this estimate is reliable within about 20% in
small-system tests, but it can fail near critical points and for states that
break a symmetry of the Hamiltonian.

When the exact free energy :math:`F_{\rm exact} = -\log Z` is available
(small systems), the older normalisation by the true error of the free energy,
:math:`N\operatorname{Var}/(F-F_{\rm exact})^2`, is obtained with
``reference="exact"`` (or by passing the free energy):

.. code-block:: python

   import numpy as np
   from scipy.special import logsumexp

   # -log Tr[exp(-beta*H)], by full diagonalisation
   energies = (beta * ham).to_qutip().eigenenergies()
   exact_f_exact = -logsumexp(-energies)

   tscore, mean_F, var_F = compute_t_score(sigma, beta * ham, exact_f_exact)

The argument ``exact_f_exact`` must be in the same units as ``beta * ham``,
i.e. :math:`-\log\mathrm{Tr}[e^{-\beta H}]` (not the Helmholtz free energy
:math:`F/k_BT`).

Variance ratio (large systems)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The **variance ratio** compares the fluctuations of a variational state with
those of the self-consistent baseline

.. math::

   R_m = \frac{\operatorname{Var}_{\sigma_m}(\hat{F})}
              {\operatorname{Var}_{\sigma_{\rm SC}}(\hat{F})},

where :math:`\sigma_m` is the variational state with :math:`m` fields and
:math:`\sigma_{\rm SC}` is the SC baseline (:math:`m=0`).  This ratio is
:math:`1` at :math:`m=0` and decreases toward :math:`0` as the
approximation improves.  It does not require :math:`F_{\rm exact}` and
is computed using :func:`~qalma.meanfield.variational.compute_variance`:

.. code-block:: python

   from qalma.meanfield import compute_variance

   var_sc  = compute_variance(sigma_sc,  beta * ham)  # baseline
   var_var = compute_variance(sigma_var, beta * ham)  # variational

   R = var_var / var_sc
   print(f"Variance ratio R = {R:.4f}")   # < 1 means improvement over SC

Example: chiral spin Hamiltonian on a triangular strip
------------------------------------------------------

The following example applies the variational MF to the chiral spin model
(see :doc:`loop_operators`) and tracks both :math:`F[\sigma]` and
:math:`R_m` as the number of auxiliary fields grows.

.. code-block:: python

   import numpy as np
   from qalma import graph_from_alps_xml, model_from_alps_xml
   from qalma.model import SystemDescriptor
   from qalma.meanfield import (
       variational_quadratic_mfa,
       compute_free_energy,
       compute_variance,
   )

   # --- Build the system ---------------------------------------------------
   L, J, chi, beta = 8, 1.0, 0.5, 2.0

   graph  = graph_from_alps_xml(name="triangular strip open",
                                parms={"L": L, "a": 1})
   model  = model_from_alps_xml(name="chiral spin")
   system = SystemDescriptor(graph, model, {"J": J, "Wilson2": chi})
   ham    = system.global_operator("Hamiltonian")

   # --- SC baseline --------------------------------------------------------
   sigma_sc = variational_quadratic_mfa(
       beta * ham, numfields=0, max_self_consistent_steps=100
   )
   f_sc    = compute_free_energy(sigma_sc,  beta * ham)
   var_sc  = compute_variance(sigma_sc, beta * ham)

   print(f"SC baseline:  F = {f_sc:.6f}  Var = {var_sc:.4g}")

   # --- Variational sweep --------------------------------------------------
   sigma_ref = sigma_sc
   for nf in [1, 2, 4, 6, 8]:
       sigma_ref = variational_quadratic_mfa(
           beta * ham,
           numfields=nf,
           sigma_ref=sigma_ref,
           max_self_consistent_steps=30,
       )
       f   = compute_free_energy(sigma_ref, beta * ham)
       var = compute_variance(sigma_ref, beta * ham)
       R   = var / var_sc
       print(f"  nf={nf:2d}:  F = {f:.6f}  Var = {var:.4g}  R = {R:.4f}")

A complete worked example including plots is available in the notebook
:doc:`../examples/example_chiral_variational_mf`.

Restoring the SU(2) symmetry
----------------------------

A mean-field state of an :math:`SU(2)`-invariant Hamiltonian (for instance,
the Heisenberg model, or the chiral model without external field) usually
breaks the symmetry, as a Néel state does. The average over the rotations,
:func:`~qalma.projections.symmetries.project_su2`, gives a state with a lower
variational free energy: the energy is unchanged, and the entropy increases by
:math:`\Delta S = S(\sigma_{\rm SR}) - S(\sigma)`. For a system of up to about
14 spin-1/2 sites, the statistics of the restored state are obtained exactly
from the decomposition in sectors of total spin, without building the full
density matrix:

.. code-block:: python

   from qalma import build_system
   from qalma.meanfield import variational_mfa
   from qalma.projections import su2_restored_statistics, su2_orbit_scale

   system = build_system("open chain lattice", "spin", L=10)
   ham = system.global_operator("Hamiltonian")
   beta, system_size = 2.0, len(system.sites)

   sigma = variational_mfa(beta * ham)
   stats = su2_restored_statistics(sigma, beta * ham)
   print(stats.entropy_gain)          # Delta S >= 0
   print(stats.relative_entropy)      # S(sigma_SR || rho), exact
   tscore = system_size * stats.variance / (
       stats.free_energy - stats.free_energy_infinity
   ) ** 2

:math:`\Delta S` depends only on the local states, not on the lattice, and
grows only logarithmically with the size,
:math:`\Delta S \simeq (D/2)\ln x + c + b/x`, where
``D, x = su2_orbit_scale(sigma)`` are the dimension of the orbit of the state
under rotations (2 for a collinear state, 3 otherwise) and the scale of the
quantum Fisher information of the rotations (``su2_orbit_scale`` is valid for
sites of any spin; for spin 1 it detects, for instance, nematic order without
magnetization, while the exact sector calculation is limited to spin-1/2
sites). The constants ``c`` and ``b`` can
be fitted from the exact values in small systems, to estimate the correction
to the free energy of larger ones, where the exact calculation is not
possible. Since :math:`\Delta S` is sub-extensive and the free energy is
extensive, the restoration is a finite-size correction. For other symmetries,
:math:`\mathbb{Z}_2` gives a constant :math:`\Delta S\to\ln 2` and :math:`U(1)`
gives :math:`\tfrac{1}{2}\ln x`.

API reference
-------------

.. autofunction:: qalma.meanfield.variational_quadratic_mfa
   :noindex:

.. autofunction:: qalma.meanfield.compute_free_energy
   :noindex:

.. autofunction:: qalma.meanfield.compute_t_score
   :noindex:

.. autofunction:: qalma.meanfield.compute_variance
   :noindex:

.. autofunction:: qalma.projections.su2_restored_statistics
   :noindex:

.. autofunction:: qalma.projections.su2_orbit_scale
   :noindex:

.. seealso::

   :doc:`loop_operators` — how to define three-body Hamiltonians.

   :doc:`/api/meanfield` — full API reference for the meanfield module.
