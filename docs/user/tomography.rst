Max-Ent tomography
==================

:func:`~qalma.tomography.maxent_tomography` reconstructs a state from the
expectation values of a set of operators. Among all the states that have those
expectation values it returns the one of *maximum entropy*, which is the
exponential of a linear combination of the operators:

.. math::

    \rho = \frac{1}{Z}\, e^{-\sum_a \lambda_a O_a},
    \qquad \mathrm{Tr}(\rho\, O_a) = m_a .

It is the least biased state that is compatible with the information given: it
does not have correlations, symmetry breaking or structure that the expectation
values do not ask for.

Using it
--------

The inputs are a system, the operators and their expectation values (for
example, the ones that an approximation gives, or the ones of a measurement)::

    from qalma.model import build_spin_chain
    from qalma.tomography import maxent_tomography

    system = build_spin_chain(2)
    site_a, site_b = sorted(system.sites)
    hamiltonian = system.global_operator("Hamiltonian")

    one_body = [system.site_operator(name, site)
                for site in (site_a, site_b) for name in ("Sx", "Sy", "Sz")]
    two_body = [system.site_operator(name, site_a) * system.site_operator(name, site_b)
                for name in ("Sx", "Sy", "Sz")]

    result = maxent_tomography(one_body + two_body, values, system)
    result.state          # GibbsDensityOperator, rho ~ exp(-sum lambda_a O_a)
    result.multipliers    # the lambda_a
    result.reproduced     # <O_a> in the state: equal to ``values``
    result.converged, result.steps, result.residual

where ``values`` is the list with the expectation values of the operators.
The state is a :class:`~qalma.operators.states.gibbs.GibbsDensityOperator`, so
it can be used as any other state of QALMA (``expect``, ``reduce``, ``to_qutip``,
...).

For the thermal state of the two spins of a Heisenberg chain at
:math:`\beta = 1` (energy :math:`-0.9225`):

.. list-table::
   :header-rows: 1

   * - Operators
     - Number
     - Newton steps
     - Trace distance to the state
   * - the three components of each spin
     - 6
     - 0
     - 0.46
   * - the same, and the three ``Sa Sa`` correlations
     - 9
     - 5
     - < 1e-9
   * - only the Hamiltonian
     - 1
     - 5
     - < 1e-9

The magnetizations of that state vanish, so the first set asks for nothing and
the answer is the maximally mixed state. The Hamiltonian is a sum of the
operators of the second set, so with them (or with the energy alone) the
exponential family contains the state and it is recovered exactly.

The problem
-----------

The multipliers are the minimum of the convex function

.. math::

    \Phi(\lambda) = \ln \mathrm{Tr}\, e^{-\sum_a \lambda_a O_a}
    + \sum_a \lambda_a m_a ,

whose gradient is :math:`m_a - \langle O_a\rangle` and whose Hessian is the
Kubo-Mori covariance matrix of the operators in the current state (the metric
of :func:`~qalma.scalarprod.build.fetch_kubo_scalar_product`, minus the product
of the means). The function minimizes it with the Newton method and a line
search, which converges in a few steps: 4 to 6 in the examples above, with 9 to
51 operators.

Diagnostics and limits
----------------------

* ``converged`` and ``residual``: the tolerance is *absolute*, on
  ``max |<O_a> - m_a|`` (``1e-10`` by default). If it is not reached a warning
  is issued and the last iterate is returned. That happens when the values are
  not the expectation values of any state (or the operators are redundant and
  the values are inconsistent: the iteration goes to the least squares
  compromise).
* On the boundary of the allowed values (a pure state) the multipliers diverge.
  Close to it, the multipliers are as accurate as ``tolerance / p``, with ``p``
  the weight of the smaller eigenvalue of the state.
* ``rank`` is the number of independent operators in the solution. If it is
  lower than the number of operators, they are linearly dependent (for example,
  ``Sz`` and ``2 Sz``) or proportional to the identity. The multipliers are then
  not unique, and the Newton steps have minimum norm.
* The operators have to be Hermitian. An operator proportional to the identity
  needs its own value.
* The implementation is dense: the operators are written as matrices over the
  sites where any of them acts, or over ``sites`` if it is given. The cost of
  each step is :math:`O(M^2 d^2 + M d^3)` for :math:`M` operators over a space
  of dimension :math:`d`, so it is meant for small supports (a site, or a
  cluster of a few sites). With ``sites`` larger than the support of the
  operators the state is the maximally mixed one over the other sites of the
  list.
