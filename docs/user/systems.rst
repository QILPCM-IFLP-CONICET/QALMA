Systems and Geometries
======================

.. contents::
   :depth: 2
   :local:

Overview
--------

A QALMA simulation starts by defining the lattice geometry and the local
Hilbert space at each site. These two ingredients together produce a
:class:`~qalma.model.SystemDescriptor`, which is the object passed to every
operator and evolution routine.

Defining a system
-----------------

The primary entry point is :func:`~qalma.model.build_system`::

    from qalma import build_system

    system = build_system("open chain lattice", "spin", L=4)

:func:`~qalma.model.build_system` takes the names of a geometry and of a model
of the ALPS libraries (see :func:`~qalma.geometry.list_geometries_in_alps_xml` and
:func:`~qalma.alpsmodels.list_models_in_alps_xml`), and the parameters of both as keyword
arguments. It combines the local basis descriptors from the model with the
connectivity information from the graph and returns a
:class:`~qalma.model.SystemDescriptor`. The two descriptors can be built
separately with :func:`~qalma.alpsmodels.model_from_alps_xml` and
:func:`~qalma.geometry.graph_from_alps_xml`.

Alternatively, it is also possible to define a graph by hand, and build a system
from it instead of working from a library::

    from qalma import build_system, GraphDescriptor

    nodes = [f"s[{i}]" for i in range(4)]
    edges_0 = [(s_i,s_j) for i, s_i in enumerate(nodes) for j, s_j in enumerate(nodes) if i < j]
    graph = GraphDescriptor(name="symplex",
                            nodes = {n:{"type":"0"} for n in nodes},
                            edges = {"0":edges_0})
    system = build_system(graph, "spin")


The SystemDescriptor
--------------------

:class:`~qalma.model.SystemDescriptor` stores all site-level information:

* ``system.sites`` — ordered dict of site names to their local data
  (dimension, identity operator, available local operators).
* ``system.dimensions`` — mapping from site name to local Hilbert space
  dimension :math:`d_i`.
* ``system.spec["graph"]`` — the :class:`~qalma.geometry.GraphDescriptor`
  with the connectivity: ``nodes`` and ``edges`` (a mapping from the name of
  each type of bond to the list of ``(site_a, site_b)`` pairs).

You can inspect the system directly::

    print(system.sites)      # {'1[0]': {...}, '1[1]': {...}, ...}
    print(system.dimensions) # {'1[0]': 2, '1[1]': 2, ...}

Global operators are evaluated lazily
+++++++++++++++++++++++++++++++++++++

The global operators of the model (``Hamiltonian`` and the others) are not
evaluated when the system is built, copied or read from a file, but the first
time they are requested::

    ham = system.global_operator("Hamiltonian")   # evaluated here, once

``global_operator(name)`` evaluates only ``name`` (and the conserved
quantities of the model, which are cheap). Reading
``system.operators["global_operators"]`` as a whole, by looking up a key or
iterating, evaluates all of them. Building a system, and loading one with
``load_operators`` or ``Simulation.load``, takes a few milliseconds
whatever the model.

A consequence: a description of the model that cannot be evaluated (for
instance, a crafted file) is reported when its operator is first requested,
and not when the system is loaded. An operator that cannot be evaluated is
remembered, and ``global_operator`` returns ``None`` for it.

Parameters and parameter sweeps
+++++++++++++++++++++++++++++++

The parameters of a system (couplings, fields...) are read-only:
``system.spec["parms"]`` raises ``TypeError`` if it is modified. The operators
that a system builds are kept in its caches, so a change in place would leave
them with the previous values. To work with other values, build a new system
with :meth:`~qalma.model.SystemDescriptor.with_parms`, which leaves the
original untouched::

    system = build_system("open chain lattice", "spin", L=6, Jz=1.0, Jxy=1.0)
    for jz in (0.0, 0.5, 1.0, 1.5):
        swept = system.with_parms(Jz=jz)
        ham = swept.global_operator("Hamiltonian")

The new system shares the graph, the model and the local spaces, so creating
it takes a few milliseconds; only the operators are evaluated again, when they
are requested. The parameters that define the graph or the local spaces (the
size of the lattice, the lattice constants, the spin of the sites) are fixed
when they are built, and cannot be changed with ``with_parms``: call
:func:`~qalma.model.build_system` again.

Operators of different systems can be combined (for instance, the difference
between the Hamiltonians at two values of a coupling); the result is
associated with the system of the first operand.

Subsystems
----------

QALMA supports partial traces and reductions over subsystems. A subsystem
is created with::

    from qalma import build_system

    system = build_system("open chain lattice", "spin", L=4)
    sub = system.subsystem(frozenset({"1[0]", "1[1]"}))

which returns a new :class:`~qalma.model.SystemDescriptor` containing only
the specified sites, preserving all local data.

Loading geometries and models from ALPS
---------------------------------------

QALMA ships with the standard ALPS model and lattice library. You can
list available models and geometries::

    from qalma import list_models_in_alps_xml, list_geometries_in_alps_xml

    print(list_models_in_alps_xml())
    print(list_geometries_in_alps_xml())

Custom parameters are passed via the ``parms`` dictionary::

    from qalma.alpsmodels import model_from_alps_xml
    from qalma.geometry import graph_from_alps_xml

    model = model_from_alps_xml(name="spin", parms={"local_S": "1", "Jz": 1.0})
    graph = graph_from_alps_xml(name="square lattice", parms={"L": 4, "W": 4})

Site coordinates
+++++++++++++++++

The position of each site is stored in ``graph.nodes[name]["coords"]``. As in
ALPS, the ``<COORDINATE>`` of a vertex of a unit cell is given in the basis of
the lattice: in a triangular lattice, ``1/3 1/3`` is one third of the sum of
the two basis vectors. Components beyond the dimension of the lattice (such as
the second leg of a strip built over a chain) are Cartesian components.
``graph.lattice`` also records the number of cells along each direction
(``"extents"``) and the boundary conditions (``"boundary"``), which are needed
to evaluate distances in periodic systems.

A unit cell with a single vertex does not need coordinates. If a cell has
several vertices without them, QALMA places them at reproducible random
positions, only to draw the graph, and logs a warning.

Fermionic models and qubits
---------------------------

When a model has fermionic quantum numbers, and each of them takes two
values (``N`` in ``spinless fermions``; ``Nup`` and ``Ndown`` in ``fermion
Hubbard``), every site is split into subsites: one qubit per fermionic
quantum number and, if the site has other quantum numbers that are not
functions of those, a single subsite with the rest::

    system = build_system("chain lattice", "fermion Hubbard", L=4, U=2)
    list(system.sites)        # ['1[0]:Nup', '1[0]:Ndown', '1[1]:Nup', ...]
    system.site_qubits["1[0]"]  # ('1[0]:Nup', '1[0]:Ndown')

The fermionic modes are mapped to Pauli strings through the Jordan-Wigner
transformation :cite:p:`JordanWigner1928,Lieb.1961`, in the order of ``system.sites``, so they anticommute also
within a site. Site operators are still requested by the name of the node
(``system.site_operator("c_up", "1[0]")``). Without a rest subsite they
are, like the global operators, sums of Pauli strings
(:class:`~qalma.operators.pauli_sum.PauliSumOperator`); with one, they are sums of
:class:`~qalma.operators.tensor_product.TensorProductOperator` (a Pauli string times local
factors on the rest subsites). A site that is not split keeps the name of
the node.

The local matrices of the ALPS library are read with the following
convention: an operator that changes a single fermionic quantum number
(``c_up``, ``cdag_down``, ...) is the corresponding mode operator, with its
Jordan-Wigner string; an operator that does not change the fermion parity
of the site (``n``, ``Sz``, ``Splus`` :math:`= c^\dagger_\uparrow
c_\downarrow`, ``Sminus`` :math:`= c^\dagger_\downarrow c_\uparrow`, ...)
is the local matrix itself.

Constrained sites: the t-J model
++++++++++++++++++++++++++++++++

The local basis of ``t-J`` has three states, an empty site and an electron
with spin up or down, and the quantum numbers ``N`` (fermionic), ``S``
:math:`= N/2` and ``Sz``. The site is split into a qubit for ``N`` and a
three-level subsite for ``Sz``::

    system = build_system("chain lattice", "t-J", L=4, t=1, J=0.4)
    list(system.sites)        # ['1[0]:N', '1[0]:Sz', '1[1]:N', ...]
    system.constrained        # True

The product of the two subsites has six states, three of them not
physical: an empty site with :math:`S_z = \pm 1/2`, and an occupied site
with :math:`S_z = 0`. The operators of the model vanish on those states and
do not mix them with the physical ones, so the physical states are a sector
of the operator

.. math::

   Q = \sum_i (1 - \Pi_i),

with :math:`\Pi_i` the projector of the site :math:`i` onto its physical
states, available as ``system.operators["global_operators"]["unphysical_sites"]``.
:math:`Q` is diagonal and commutes with every operator of the model; the
physical states are those with :math:`Q = 0`. Spectra, ground states and
Gibbs states must be taken in that sector, for instance by adding
:math:`\Lambda Q` with a large :math:`\Lambda` to the generator of a Gibbs
state (the error is :math:`O(e^{-\Lambda})`). The same holds for
``alternative t-J``, split into two qubits ``Nup`` and ``Ndown`` with the
doubly occupied state excluded.

Product states over the subsites can impose :math:`Q = 0` only in trivial
cases: for mean-field methods, the subsites of a node must be in the same
block.

``build_system(..., qubit_split=True)`` forces the representation for any
model whose sites are products of two-level quantum numbers (e.g. spin 1/2
chains, as qubits without strings), and ``qubit_split=False`` disables it.

.. _site_order:

Order of the sites
------------------

The argument ``site_order`` of :func:`~qalma.model.build_system` sets the
order of the nodes of the graph in ``system.sites``. This order fixes the
Jordan-Wigner strings of the fermions, and the chain of the matrix product
states (:doc:`mps_ground_state`). It takes the values:

``"lattice"`` (default)
   The order in which the lattice defines the nodes. The chain of the matrix
   product states is then the natural order of the names.

``"auto"``
   An order in which the nodes linked by a bond are close to each other, also
   used by default for the matrix product states.

a list of node names
   That order, also used by default for the matrix product states::

      build_system("open square lattice", "fermion Hubbard", L=3, W=2,
                   site_order=["1[0, 0]", "1[0, 1]", "1[1, 0]",
                               "1[1, 1]", "1[2, 0]", "1[2, 1]"])

The automatic order minimizes :math:`\sum_b c_b^2`, where :math:`c_b` is the
number of bonds of the graph cut by the :math:`b`-th bond of the chain. The
search starts from the spectral order of the graph and from the natural and
lattice orders, and moves one node at a time while the cost decreases. It is a
heuristic: the cost does not decide the accuracy of a DMRG, and the minimum
is not warranted. It takes into account the bonds of the graph, but not the
couplings of ``<PAIRTERM>``.

The physics does not depend on the order. However, the Pauli strings that
represent a fermionic operator do, and hence operators of two systems that
order their fermionic sites differently cannot be combined: such an operation
raises ``ValueError``.

.. seealso::

   :mod:`qalma.model`, :mod:`qalma.geometry`, :mod:`qalma.alpsmodels`
