.. _utilities:

Utilities: export, drawing and fits
===================================

.. contents::
   :depth: 2
   :local:

The module :mod:`qalma.utils` collects helper functions to inspect and
post-process the objects of QALMA. This page describes the ones that export
operators to Mathematica, draw the support of an operator, and fit
the output of optimizations.

Exporting to Mathematica
------------------------

:func:`~qalma.utils.operator_to_wolfram` returns a string with a Wolfram
Language expression that represents an operator, which can be pasted into a
Mathematica notebook. Local and product operators are exported as a
``KroneckerProduct`` with one factor for each site of the system, in the order
of the sites of the system; sums are exported as sums.

.. code-block:: python

   from qalma.model import build_spin_chain
   from qalma.utils import operator_to_wolfram

   system = build_spin_chain(2)
   sx0 = system.site_operator("Sx", "1[0]")
   print(operator_to_wolfram(sx0))

Output::

   KroneckerProduct[{
   {0.0, 0.5},
   {0.5, 0.0}
   }, {
   {1.0, 0.0},
   {0.0, 1.0}
   }]

The matrix of a ``qutip.Qobj`` or of any other operator is exported as a list
of lists, using :func:`~qalma.utils.matrix_to_wolfram`. This function writes
integers as WL integers, the remaining real numbers as machine reals, and
complex numbers with ``I``:

.. code-block:: python

   import numpy as np

   from qalma.utils import matrix_to_wolfram

   print(matrix_to_wolfram(np.array([[1, 0], [0, -2]])))
   print(matrix_to_wolfram(np.array([[1.5, 2j]])))

Output::

   {
   {1, 0},
   {0, -2}
   }
   {
   {1.5, 2I}
   }

Drawing operators
-----------------

:func:`~qalma.utils.draw_operator` draws an operator over the graph of its
system. A term acting on one site is drawn as a disk on the site, a term
acting on two sites as an ellipse around both, and a term acting on more sites
as a closed line through them. The terms of a sum are drawn one by one. The
function needs `matplotlib` (see :doc:`configuration`).

.. code-block:: python

   import matplotlib.pyplot as plt

   from qalma.model import build_spin_chain
   from qalma.utils import draw_operator

   system = build_spin_chain(6)
   site = lambda name, i: system.site_operator(name, f"1[{i}]")
   op = (
       site("Sz", 0)
       + site("Sx", 1) * site("Sx", 2)
       + site("Sx", 3) * site("Sx", 4) * site("Sx", 5)
   )

   fig, ax = plt.subplots()
   ax.set_ylim(-.5,.5)
   draw_operator(op, ax)
   system.spec["graph"].draw(ax)
   plt.show()


.. image:: figures/utilities/fig_1.png
   :alt: Output
   :align: center
   :width: 400px

The function returns the axis, and it does not draw the graph itself: the
nodes and the edges are drawn with the ``draw`` method of the graph, as in the
:doc:`../quickstart`.

Layout of graphs without coordinates
------------------------------------

Drawing a graph needs the coordinates of its nodes. Graphs read from an ALPS
library usually have them, but graphs built by hand, or read from a library
entry that does not define the positions, may not. In that case
:meth:`~qalma.geometry.GraphDescriptor.complete_coordinates` (called when the
graph is created) chooses the missing positions by minimizing the energy

.. math::

   E = \sum_{i<j} \frac{1}{|x_i - x_j|}
     + \sum_{(i,j)\in\mathrm{bonds}} \frac{k_{t_{ij}}}{2}\,|x_i - x_j|^2
     + \frac{\kappa}{2}\sum_i |x_i|^2 .

All the pairs of nodes repel each other, and the nodes linked by a bond of
type :math:`t` are joined by a spring of constant :math:`k_t = k_0/(1+t)^2`, so
that bonds of higher type are weaker and, therefore, longer. The last term is
a weak trap that keeps unconnected nodes and components at a finite distance.

.. code-block:: python

   import matplotlib.pyplot as plt

   from qalma.geometry import GraphDescriptor

   # Two rings joined by a bond of type 3. No coordinates are given.
   names = [f"a{i}" for i in range(5)] + [f"b{i}" for i in range(5)]
   nodes = {n: {"type": "0", "coords": None} for n in names}
   edges = {
       "0": [(f"a{i}", f"a{(i+1)%5}") for i in range(5)]
       + [(f"b{i}", f"b{(i+1)%5}") for i in range(5)],
       "3": [("a0", "b0")],
   }
   graph = GraphDescriptor("two rings", nodes, edges, None)

   fig, ax = plt.subplots()
   graph.draw(ax)
   plt.show()

.. image:: figures/utilities/fig_2.png
   :alt: Two rings joined by a long, weak bond
   :align: center
   :width: 200px

Some details to take into account:

* Nodes that already have coordinates are not moved, but they still repel
  and attract the other nodes. Coordinates of one dimension are completed with
  a zero for the layout (the stored ones are not modified), so the new nodes
  have at least two coordinates; if the existing coordinates have three
  components, so do the new ones.
* The types of the bonds are read as integers (``"0"``, ``"1"``, ...). A
  type that is not a number is replaced by its position among the bond types
  of the graph.
* The starting positions are random but reproducible. The constants
  :math:`k_0`, :math:`\kappa` and the seed can be changed by calling
  ``graph.complete_coordinates(spring=..., trap=..., seed=...)``; only the
  nodes without coordinates are modified.
* For nodes of a lattice, the positions are built from the unit cell and the
  basis vectors, and this energy is not used.
* The cost grows as the square of the number of nodes.

Convex fits
-----------

:func:`~qalma.utils.convex_fit_derivative` estimates the derivative of a
function that is known to be convex or concave from noisy samples, for
instance the magnetization as the derivative of the free energy with respect to
a field. It fits a cubic spline whose second derivative has a given sign, so
that the derivative that it returns is monotonic. The samples do not need to
be sorted, and the derivatives are returned in the order of the samples.

.. code-block:: python

   import numpy as np

   from qalma.utils import convex_fit_derivative

   rng = np.random.default_rng(0)
   fields = np.linspace(0.0, 2.0, 40)
   free_energy = -np.log(2 * np.cosh(fields / 2)) + 1e-3 * rng.normal(size=40)

   # The free energy is concave as a function of the field (convexity=-1).
   slope = convex_fit_derivative(list(zip(fields, free_energy)), convexity=-1)
   print(bool(np.all(np.diff(slope) < 1e-6)))  # the slope is decreasing

   exact = -0.5 * np.tanh(fields / 2)
   print(bool(np.abs(np.array(slope) - exact).max() < 0.05))

Output::

   True
   True

With the default ``convexity=-1`` the fit is concave, and with
``convexity=1`` it is convex. The function also takes the optional
parameter ``prefactor``, useful to convert derivatives into
expectation values.
