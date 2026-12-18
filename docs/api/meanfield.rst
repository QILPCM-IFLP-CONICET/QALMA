qalma.meanfield
===============

.. automodule:: qalma.meanfield
   :members:
   :show-inheritance:
   :no-index:

qalma.meanfield.meanfield
--------------------------

.. automodule:: qalma.meanfield.meanfield
   :members:
   :undoc-members:
   :show-inheritance:

qalma.meanfield.self\_consistent\_projections
----------------------------------------------

.. automodule:: qalma.meanfield.self_consistent_projections
   :members:
   :undoc-members:
   :show-inheritance:

qalma.meanfield.mfa
-------------------

.. automodule:: qalma.meanfield.mfa
   :members:
   :show-inheritance:

qalma.meanfield.variational
----------------------------

.. automodule:: qalma.meanfield.variational
   :members:
   :undoc-members:
   :show-inheritance:

qalma.meanfield.symmetry\_breaking
----------------------------------

.. automodule:: qalma.meanfield.symmetry_breaking
   :members:
   :show-inheritance:

qalma.meanfield.product\_kernel
-------------------------------

.. automodule:: qalma.meanfield.product_kernel
   :members:
   :undoc-members:
   :show-inheritance:

qalma.meanfield.spa
-------------------

.. automodule:: qalma.meanfield.spa
   :members:
   :inherited-members:
   :show-inheritance:

qalma.meanfield.spa\_lattice
-----------------------------

.. automodule:: qalma.meanfield.spa_lattice
   :members:
   :inherited-members:
   :show-inheritance:

qalma.meanfield.gibbs\_partial\_trace
--------------------------------------

.. automodule:: qalma.meanfield.gibbs_partial_trace
   :members:
   :undoc-members:
   :show-inheritance:

qalma.meanfield.rpa
--------------------

The RPA reduction adds to the mean-field generator of a reduced Gibbs state
the contribution of the Gaussian fluctuations of the environment.

The class :class:`~qalma.meanfield.rpa.RPAGibbsDensityOperator` is a Gibbs
state whose partial traces (and therefore the expectation values computed
from them) include the RPA correction by default, and which stores the data
of the RPA that do not depend on the subsystem
(:class:`~qalma.meanfield.rpa.rpa_structure.RPAStructure`) to reuse them in successive
reductions:

.. code-block:: python

    from qalma.meanfield.rpa import RPAGibbsDensityOperator

    state = RPAGibbsDensityOperator(k, dynamic=True)
    rho_a = state.partial_trace(sites)     # mean field + RPA
    rho_b = state.partial_trace(other)     # reuses state.rpa_structure

Besides the correction of the generator (``dynamic=False`` or ``True``), the
option ``hybrid=True`` keeps the subsystem exact and treats only the
environment in the RPA, solving a non perturbative problem in the coupling
(:func:`~qalma.meanfield.rpa.rpa_hybrid_state`); the full bosonization of the
system gives the entropies and negativities of the bosonic RPA state
(:meth:`~qalma.meanfield.rpa.RPAGibbsDensityOperator.rpa_entropy`,
:meth:`~qalma.meanfield.rpa.RPAGibbsDensityOperator.rpa_negativity`).

.. automodule:: qalma.meanfield.rpa
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: qalma.meanfield.rpa.rpa_structure.RPAStructure
   :members:
   :exclude-members: generator, sigma_mf, static_gap, m_full, local_basis, positions, zero_rtol

.. autofunction:: qalma.meanfield.rpa.rpa_structure.build_rpa_boson_system

.. autodata:: qalma.meanfield.rpa.environment.ENVIRONMENTS

.. autofunction:: qalma.meanfield.rpa.environment.rpa_zero_modes

.. autofunction:: qalma.meanfield.rpa.environment.environment_modes

.. autofunction:: qalma.meanfield.rpa.environment.static_kernel

.. autofunction:: qalma.meanfield.rpa.dynamic.dynamic_generator_correction

.. autodata:: qalma.meanfield.rpa.dynamic.TAU_RTOL

.. autodata:: qalma.meanfield.rpa.dynamic.MAX_N_TAU

.. autofunction:: qalma.meanfield.rpa.functions.rpa_entanglement_entropy

.. autofunction:: qalma.meanfield.rpa.functions.rpa_negativity

.. automodule:: qalma.meanfield.rpa.bosonized
   :no-members:

If the mean-field state breaks a continuous symmetry, the bosonic problem has
zero modes. They are detected and removed (their number is given by
:meth:`~qalma.meanfield.rpa.RPAGibbsDensityOperator.rpa_zero_modes`), the
orientation of the order parameter is fixed, and the symmetry must be restored
with the ``symmetry_projections`` of the state, for instance
``project_conserved_quantity`` for a U(1) symmetry. The thermal fluctuations of
the conserved charge conjugate to each zero mode are included in the hybrid
reduction. The entropies and negativities of the full bosonization are not
defined in the presence of zero modes.
