Models and Hamiltonians
=======================

.. contents::
   :depth: 2
   :local:

Overview
--------

Once a :class:`~qalma.model.SystemDescriptor` is available, QALMA can
assemble many-body Hamiltonians and other global operators from the term
descriptors stored in the ALPS model definition.

Building the Hamiltonian
------------------------

Build the system with :func:`~qalma.model.build_system`, which takes the
names of the geometry and of the model in the ALPS libraries, and the
parameters of both as keyword arguments. The global operators defined by the
model are then obtained with
:meth:`~qalma.model.SystemDescriptor.global_operator`::

    from qalma import build_system

    system = build_system("open chain lattice", "spin", L=6)
    ham = system.global_operator("Hamiltonian")

The names of the available geometries and models are returned by
:func:`~qalma.geometry.list_geometries_in_alps_xml` and
:func:`~qalma.alpsmodels.list_models_in_alps_xml`, and the names of the global operators
of a system are ``tuple(system.operators["global_operators"])``. The
descriptors that :func:`~qalma.model.build_system` combines can also be built apart
with :func:`~qalma.alpsmodels.model_from_alps_xml` and :func:`~qalma.geometry.graph_from_alps_xml`,
for instance to inspect them.

The returned object is a :class:`~qalma.operators.arithmetic.SumOperator`
— a linear combination of :class:`~qalma.operators.product.ProductOperator`
terms, one per bond or site term in the Hamiltonian definition.

Site and bond operators
-----------------------

Global operators that are sums of local terms, like the total :math:`S^z`,
are also obtained with ``global_operator``. The operators of a single site
are obtained with :meth:`~qalma.model.SystemDescriptor.site_operator`, using
the name of the operator and the name of the site::

    Sz_total = system.global_operator("Sz")   # sum of local Sz
    Sz_0 = system.site_operator("Sz", "1[0]")  # single-site

The operator of a bond is built with
:meth:`~qalma.model.SystemDescriptor.bond_operator`, which takes the name
of the bond operator defined in the model and the names of the two sites::

    bond_op = system.bond_operator("exchange", "1[0]", "1[1]")

Quantum numbers and symmetries
-------------------------------

The local basis at each site is labeled by quantum numbers defined in the
ALPS model (e.g. :math:`S^z` for spin models, particle number for bosonic
or fermionic models). These labels are stored in
``system.sites[site]["qn"]``.

QALMA does not impose global symmetry sectors automatically, but the
functions :func:`~qalma.projections.symmetries.project_conserved_quantity`,
:func:`~qalma.projections.symmetries.project_parity_like`,
:func:`~qalma.projections.symmetries.project_su2` (rotations of the total spin;
a group average, not a dephasing in the eigenbasis of the Casimir operator) and
:func:`~qalma.projections.symmetries.project_time_reversal` of
``qalma.projections`` project operators and states onto symmetric
subspaces; see their documentation, and the section on projections of the
:doc:`rpa` page for an example.

.. seealso::

   :doc:`/api/qalma`, :doc:`/api/projections`
