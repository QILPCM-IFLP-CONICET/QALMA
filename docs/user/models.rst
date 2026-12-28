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

The operators of a block of sites that are invariant under the symmetries
of a state are the ones that its reduced state can depend on.
:func:`~qalma.projections.invariants.invariant_operator_basis` builds an
orthonormal basis of them, for charges (as the total :math:`S^z`, or the three
components of the spin for :math:`SU(2)`), parities and time reversal, and
:func:`~qalma.projections.invariants.conserved_charges` finds which charges
commute with a Hamiltonian or a generator. For spins :math:`1/2` there are 1,
5 and 19 invariant operators of one, two and three sites under rotations
about :math:`z`, instead of 3, 15 and 63 operators without symmetry, and 0, 1
and 4 under :math:`SU(2)`::

    from qalma.projections.invariants import (
        conserved_charges, invariant_operator_basis,
    )

    charges = conserved_charges(hamiltonian)        # ('Sx', 'Sy', 'Sz'), or ('Sz',)
    basis = invariant_operator_basis(system, ("1[0]", "1[1]"), charges=charges)
    # the operators are ordered by support: first those of a single site

.. seealso::

   :doc:`/api/qalma`, :doc:`/api/projections`

Long-range interactions
-----------------------

ALPS only couples the sites linked by a bond. QALMA adds the ``<PAIRTERM>``
element, which couples every unordered pair of sites, chosen by their type::

    <PAIRTERM name="coulomb density" source="i" target="j">
      <PARAMETER name="Vc" default="0"/>
      <SITEPARAMETER name="q" default="1"/>
      Vc*q(i)*q(j)/r*n(i)*n(j)
    </PAIRTERM>

A term at the root of the library is a template, used in a ``<HAMILTONIAN>``
or a ``<GLOBALOPERATOR>`` with ``<PAIRTERM ref="coulomb density"/>``. The
library defines ``dipolar``, ``coulomb density`` and ``yukawa density``.

The expression can use:

* ``r``, ``dx``, ``dy``, ``dz``, ``nx``, ``ny``, ``nz``: distance,
  displacement from the source to the target and its unit vector, along the
  Cartesian axes (also the spin axes).
* ``q(i)``: the value of the site parameter ``q`` on the site ``i``, taken from
  the node of the graph (``graph.nodes[name]["q"]``, or a ``<PARAMETER>`` of
  the ``<VERTEX>``), else from the parameter ``q0``, ``q1``, ... of its site
  type, else from the parameter ``q``, else from the default.

The attributes ``sourcetype`` and ``targettype`` restrict the types of the two
sites, and ``rmax`` the distance between them. If two sites can play both
roles, the term must be invariant under their exchange. The sum has no factor
:math:`1/2`, and adds to the bond terms.

The positions of the sites must be given by the graph. Versions of QALMA without
this extension ignore ``<PAIRTERM>`` elements.

Periodic boundary conditions
++++++++++++++++++++++++++++

Along the periodic directions of a lattice, the sample is repeated in flat
space (a flat torus: a periodic chain is a straight line, not a ring), and each
pair interacts through the closest copy of the target. This *minimum image*
convention is the default, and the only one implemented; it can be written as
the attribute ``periodic="minimum-image"``. Then ``r``, ``dx``, ``nx``, etc.
refer to that copy, and ``rmax`` applies to its distance. When several copies
are at the same distance, as for antipodal sites, the term is the average over
them, which keeps the symmetries of the lattice.

The interaction is truncated at about half the size of the sample, so slowly
decaying couplings have finite-size corrections. A site does not interact with
its own copies.

Ewald summation
~~~~~~~~~~~~~~~

For the Coulomb and the dipolar interactions, the sum over *all* the copies of
the sample can be done exactly with the Ewald method. It is selected with
``periodic="ewald"`` and the attribute ``kernel``::

    <PAIRTERM periodic="ewald" kernel="coulomb" name="coulomb Ewald">
      <PARAMETER name="Vc" default="0"/>
      <SITEPARAMETER name="q" default="1"/>
      Vc*q(i)*q(j)/r*n(i)*n(j)
    </PAIRTERM>

    <PAIRTERM ref="dipolar" periodic="ewald" kernel="dipolar" surface="vacuum"/>

* ``kernel="coulomb"``: the expression must be ``c/r``, where ``c`` is any
  operator. The lattice sum :math:`\sum_n 1/|\delta+n|` is conditionally
  convergent: as usual, a uniform neutralizing background is assumed, which
  fixes the sum. A site also interacts with its own copies, through a
  one-body term.
* ``kernel="dipolar"``: the expression must be of the form
  :math:`(\mathrm{Tr}K - 3\, n\cdot K\cdot n)/r^3`, with :math:`K_{ab}` a
  symmetric tensor of operators, as in the ``dipolar`` term. The attribute
  ``surface`` selects the boundary term of the conditionally convergent sum:
  ``"tinfoil"`` (the default) for a sample embedded in a perfect conductor,
  and ``"vacuum"`` for the sum over growing spheres in vacuum, which adds the
  depolarization term :math:`-\tfrac{4\pi}{3V}\delta_{ab}`.

The three directions of the lattice must be periodic, and ``rmax`` cannot be
used. The cell may be oblique. Other kernels (for example the Yukawa
interaction, which decays exponentially and is well served by the minimum image
convention) and slab geometries (two periodic directions) are not implemented.
The cost is the same as for the minimum image convention: one coupling for
each pair of sites of the sample.

Since the number of pairs grows as :math:`N^2`, so do the size of the
operators and, faster, the cost of the MPS methods.

For large systems in which most pairs of sites are coupled, the two-body terms
(long-range or bond terms) can be stored as a single coupling matrix::

    ham = system.global_operator("Hamiltonian", compact=True)

The result is the same operator, a
:class:`~qalma.operators.CouplingOperator` plus the one-body terms. Averages
and variances in product states, the variational mean field, the t-score and
the RPA work directly with the couplings or with their two-site blocks. Other
operations, like products, commutators or ``to_qutip``, first expand it as a
sum of two-site operators, so they save nothing. The mean field still builds
the block of each pair while it runs. Site types split in qubits are not
supported.

Exporting to ALPS 2.x
---------------------

The libraries of models and lattices of QALMA are in the format of the ALPS
project, which QALMA reads. The functions of :mod:`qalma.io.alps` write the
other direction: the job files of the legacy applications of ALPS 2.x
(``fulldiag``, ``sparsediag``, ``loop``, ``dirloop_sse``, ``worm``, ``dmrg``,
...), for instance to obtain reference results with a quantum Monte Carlo
method for a system without frustration::

    from qalma import build_system
    from qalma.io.alps import export_alps_job

    system = build_system("chain lattice", "spin", L=8, J=1)
    job = export_alps_job(
        system, "run", "heisenberg", parameters={"temperature": 0.5}, seed=1
    )

This writes ``run/heisenberg.in.xml`` (the job) and
``run/heisenberg.task1.in.xml`` (the parameters). The ALPS application is run
on the job file from that directory, for example
``dirloop_sse --write-xml heisenberg.in.xml``. The parameters that depend on
the application (``temperature`` and the parameters of the sampling) are given
in ``parameters``; a list of dictionaries defines one task for each element.

The lattice is referred to by name if it is the same as the one of ALPS 2.3.0.
Otherwise (QALMA's ``ladder``, for example, has more edges than the one of
ALPS), or if ``graph="explicit"``, the graph is written to a lattice library
``<name>.lattices.xml`` that the parameter ``LATTICE_LIBRARY`` points to. An
explicit graph has no translation symmetry for ALPS.

The export is a *partial* map, because ALPS 2.x only has terms of up to two
bodies on the edges of a graph. :class:`~qalma.io.alps.AlpsExportError` is
raised, instead of truncating the system, for

* models that ALPS 2.3.0 does not define: the long range ones that use
  ``<PAIRTERM>`` (``dipolar spin``, ``coulomb boson Hubbard``,
  ``yukawa boson Hubbard``), the ones with terms of three or more bodies
  (``chiral spin``, ``spin loop``), and the systems built from the dimensions of
  the sites;
* the ``spin`` model with a nonzero ``Alpha``, which is an extension of QALMA;
* graphs with loops, or whose sites have the parameters that the long range
  terms read.

The geometry can be exported when the model cannot. A graph that has no loops
and no site parameters (see
:func:`~qalma.io.alps.check_alps_graph_representable`) is an ordinary ALPS
graph, whatever the model that lives on it:

.. code-block:: python

    from qalma.io.alps import (
        export_alps_geometry,
        export_alps_lattice_library,
        export_alps_model_library,
    )

    system = build_system("chain lattice", "dipolar spin", L=8)
    export_alps_geometry(system, "run", "dipolar")  # run/dipolar.lattices.xml

    # The lattices of QALMA that ALPS 2.x can read, with their parameters
    report = export_alps_lattice_library("run/qalma.lattices.xml")
    report.exported, report.skipped  # the ones with loops are skipped

    # The models of QALMA without long range or loop terms
    models = export_alps_model_library("run/qalma.models.xml")

Only the geometry is written. The terms of the model that ALPS does not have
(``<PAIRTERM>``, loop terms) are not, so these files are for the models that
ALPS defines (or that the user defines in an ALPS model library), on the
lattices that QALMA adds. :func:`~qalma.io.alps.export_alps_lattice_library`
copies the definitions of the library of QALMA (``<LATTICEGRAPH>``,
``<LATTICE>`` and ``<UNITCELL>``), so the lattices keep their parameters
(``L``, ``W``) and translation symmetry; the library file is the
``LATTICE_LIBRARY`` of the job.

In the same way, :func:`~qalma.io.alps.export_alps_model_library` copies the
``<HAMILTONIAN>`` entries of the library of QALMA, with the ``<BASIS>``,
``<SITEBASIS>`` and named operators (``exchange_xy``, ``Sx``, ...) that they
use. The Hamiltonians with ``<PAIRTERM>`` or ``<LOOPTERM>`` (``dipolar spin``,
the Coulomb and Yukawa Hubbard models, ``spin loop``, ``chiral spin``) are
left out. The file is the ``MODEL_LIBRARY`` of the job. It also defines the
extension of QALMA of the ``spin`` model (the parameter ``Alpha``, which uses
``exchange_x``). :func:`~qalma.io.alps.export_alps_job` still rejects a
nonzero ``Alpha``, so a job for it has to be written with
:func:`~qalma.io.alps.write_alps_job` (this has not been tried with ALPS).

The quantum Monte Carlo applications of ALPS (``loop``, ``dirloop_sse``,
``worm``) require a Hamiltonian without a sign problem in the basis of the
model. :func:`~qalma.io.alps_sign.check_sign_problem` applies to a system the
test of ``checksign`` of ALPS 2.x (the sign of the matrix elements of each bond
and site, and the frustration of the loops of the graph), without ALPS:

.. code-block:: python

    from qalma.io.alps_sign import check_sign_problem

    check = check_sign_problem(system)
    if check.has_sign_problem:
        print("Monte Carlo with a sign problem:", check.reason)

For example, the antiferromagnet on a chain of even length passes, and the
chain with next-nearest neighbor coupling, the triangular lattice and the
antiferromagnet in a transverse field do not. It is a test of the structure of
the Hamiltonian, not of the severity of the problem, and it depends on the
basis. :func:`~qalma.io.alps_run.run_alps_checksign` runs the executable of
ALPS on the exported job instead, for comparison. The check only handles terms
of one and two sites, and raises ``UnsupportedOperatorError`` otherwise.

Sign problem and low temperatures in practice
+++++++++++++++++++++++++++++++++++++++++++++

Two observations with ``dirloop_sse`` of ALPS 2.3.0, on a chain of 8 sites with
next-nearest neighbor coupling (``nnn chain lattice``, ``J=1``,
``temperature=0.5``, ``Steps=100``):

* At low temperature the defaults are not enough. With ``J_prima=0`` and
  ``J_prima=0.5`` the application stops with exit status 255 and the message
  ``nnonzero reached the maximum value. Please increase THERMALIZATION or set
  INITIAL_CUTOFF``. Passing ``THERMALIZATION=5000`` and ``INITIAL_CUTOFF=200`` as
  ``parameters`` of the job is enough here. The application writes the result
  file before it stops, so :func:`~qalma.io.alps_run.run_alps_job` checks the
  exit status and raises :class:`~qalma.io.alps_run.AlpsRunError` with this
  message. The cutoff needed grows with the number of sites :math:`N` and with
  :math:`1/T`: for Heisenberg chains and square lattices of up to 16 sites at
  :math:`T\ge0.5`, ``INITIAL_CUTOFF`` of about :math:`4N/T+100` and
  ``THERMALIZATION=20000`` were enough.
* With a sign problem (``J_prima=0.5``) the run ends, and the application prints
  ``Warning: hamiltonian has a sign problem``, which
  :func:`~qalma.io.alps_run.run_alps_job` issues as an
  :class:`~qalma.io.alps_run.AlpsRunWarning` (``warn=False`` silences it,
  ``run.warnings`` has the lines). **The results can be wrong, not only noisy.**
  The exact energy at this temperature is :math:`-2.210` (the ground state,
  :math:`-3.000`, is a lower bound). Two runs in new directories with the same
  parameters and the same ``seed`` gave:

  .. list-table::
     :header-rows: 1

     * - Run
       - Energy
       - Measurements
       - Average sign
     * - 1
       - :math:`-3.326 \pm 0.022`
       - 62485
       - :math:`1.0 \pm 0.0`
     * - 2
       - :math:`-2.753 \pm 0.317`
       - 145925
       - :math:`0.36 \pm 0.08`

  Run 1 is impossible (the energy is below the ground state) and has a small
  error and a sign of exactly 1: it never sampled configurations of negative
  sign (the warning of ALPS says that, with ``EPSILON=0``, the ergodicity has
  to be checked). Run 2 is compatible with the exact value, but its error is
  more than thirty times larger than that of a chain without frustration
  (:math:`-2.761 \pm 0.011`, 89000 measurements, for ``J_prima=0``). In
  another run the average sign was :math:`0.32 \pm 0.08`, with a time of
  autocorrelation of 515 measurements (1.3 for the energy of the chain without
  frustration), so 150000 measurements are worth about a hundred and fifty
  independent ones; the sign alone would give a factor 3.
  :attr:`~qalma.io.alps_results.AlpsResults.average_sign` is the observable
  ``Sign``. The runs of the same ``seed`` differ in the number of measurements,
  see :ref:`alps-run-length`.

The parameter ``EPSILON`` of the SSE applications (``0`` by default) makes
the sampling ergodic. The same system, with three runs of 20 seconds for each
value (new directories, seeds 1, 2 and 3, exact energy :math:`-2.210`):

.. list-table::
   :header-rows: 1

   * - ``EPSILON``
     - Energies of the runs
     - Average sign
   * - 0
     - :math:`-3.338 \pm 0.023`, :math:`5416 \pm 554`, :math:`-3.181 \pm 0.073`
     - 1.00, 0.03, 0.69
   * - 0.05
     - :math:`-2.167 \pm 0.041`, :math:`-2.200 \pm 0.035`, :math:`-2.192 \pm 0.041`
     - 0.25
   * - 0.2
     - :math:`-2.199 \pm 0.030`, :math:`-2.205 \pm 0.033`, :math:`-2.175 \pm 0.034`
     - 0.26

With ``EPSILON=0`` none of the three runs is right (one is below the ground
state and another is at :math:`5416`), and the average sign changes from run to
run. With ``EPSILON>0`` all the runs agree with the exact value, and the sign
is the same in all of them. A sign that changes between runs is the warning.

For these reasons, run :func:`~qalma.io.alps_sign.check_sign_problem` before
running a quantum Monte Carlo. If the model has a sign problem, do not trust a
run unless its average sign is clearly below 1 and its errors are consistent
with it, and compare with the exact diagonalization when the system is small.

The exact values are the ones of
:func:`~qalma.io.alps_results.spectrum_thermodynamics` on the spectrum of the
system. The numbers above come from one run each.

Installing ALPS 2.x
+++++++++++++++++++

ALPS 2.x is not a dependency of QALMA, and it is not installed with it. The
package of conda-forge is ``alps`` 2.3.0, which needs Python 2.7, so it goes in
an environment of its own. The executables are the only thing that QALMA uses
(``fulldiag``, ``dirloop_sse``, ``loop``, ``worm``, ``checksign``, ...):

.. code-block:: bash

    micromamba create -n alps2.3cf --override-channels -c conda-forge "alps=2.3.0" "python=2.7"

(``conda`` and ``mamba`` take the same arguments.) The environment does not have
to be activated: QALMA runs the executables from its ``bin`` directory, which is
named in the argument ``bin_dir`` of the functions that launch them or in the
environment variable ``ALPS_BIN``:

.. code-block:: bash

    export ALPS_BIN=~/.mamba/envs/alps2.3cf/bin   # see "micromamba env list"
    $ALPS_BIN/fulldiag                            # prints "No job file specified"

Use **only** the ``conda-forge`` channel (``--override-channels``). If the
solver takes ``libboost`` 1.65.1 from the ``defaults`` channel (``pkgs/main``)
together with the ``alps`` of conda-forge, the two were built with a different
C++ ABI and the executables fail at start with an error like
``undefined symbol: _ZNK5boost15program_options22error_with_option_name23substitute_placeholders...``.
``micromamba list -n <env>`` shows the channel of each package; if ``libboost``
or ``alps`` do not come from conda-forge, create the environment again with the
command above.

The tests that run ALPS are skipped if the executables are not found. To run
them:

.. code-block:: bash

    ALPS_BIN=~/.mamba/envs/alps2.3cf/bin pytest test/io/test_alps_integration.py -v

Running ALPS and reading the results
++++++++++++++++++++++++++++++++++++

ALPS 2.x is not a dependency of QALMA (the conda-forge package ``alps=2.3.0``
needs Python 2.7, so it has its own environment). :func:`~qalma.io.alps_run.run_alps_job`
runs its executables as subprocesses on the exported job, and
:func:`~qalma.io.alps_results.read_alps_results` reads the HDF5 file of each
task:

.. code-block:: python

    from qalma.io.alps_run import run_alps_job

    job = export_alps_job(system, "run", "heisenberg", parameters={"temperature": 2.0})
    run = run_alps_job(job, "dirloop_sse", bin_dir="~/.mamba/envs/alps2.3cf/bin")
    energy = run.results()[0]["Energy"]
    print(energy.mean, energy.error)

The directory of the executables is ``bin_dir``, or the environment variable
``ALPS_BIN``, or the ``PATH``. The application runs in the directory of the job,
which is where ALPS looks for the library files named in the job. ALPS can fail
and exit with status 0, so the launcher checks that the result file of every
task is there, and raises :class:`~qalma.io.alps_run.AlpsRunError` with the
output of the application if it is not. The output of earlier runs of the same
job (result files and checkpoints) is removed before running, because a stale
result file would be taken for a new one; ``resume=True`` keeps it, to continue
a run. ``evaluate=[...]`` runs
``<application>_evaluate`` afterwards (``fulldiag_evaluate``, ``worm_evaluate``,
...); the results of that step are files of ALPS that are not read here.

The reader returns the parameters, the observables of a Monte Carlo run (mean,
error, number of measurements, autocorrelation time) or the spectrum of a
diagonalization, with the quantum numbers of each sector. For a spectrum,
:meth:`~qalma.io.alps_results.AlpsResults.thermodynamics` gives the energy,
free energy, entropy and specific heat at a temperature. The observables keep
the conventions of ALPS: ``Energy`` is the total energy and ``Energy Density``
the one per site.

.. _alps-run-length:

Length and seed of a Monte Carlo run
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Measured with ``dirloop_sse`` of ALPS 2.3.0 on a chain of 6 sites
(``temperature=1``, ``THERMALIZATION=1000``, ``INITIAL_CUTOFF=200``, ``seed=1``,
time limit of 30 seconds):

.. list-table::
   :header-rows: 1

   * - ``Steps``
     - Time
     - Measurements of ``Energy``
     - Error of ``Energy``
   * - 10
     - 0.5 s
     - 61827
     - 0.0139
   * - 30 to 100000
     - 1.0 s
     - 165000 to 168000
     - 0.0079
   * - 10000000
     - 31 s
     - 6172113
     - 0.0015

* ``Steps`` (the same as ``SWEEPS``) is the number of sweeps to measure, but ALPS
  only checks whether it is done between slices of about a second of work. A
  run lasts at least one slice, and in a system this small a slice is already
  more than 100000 sweeps. In that range, a larger ``Steps`` changes nothing,
  and the number of measurements is not ``Steps``. To measure longer, take a
  larger ``Steps`` than what fits in a slice (here, a million or more). The
  option ``time_limit`` of :func:`~qalma.io.alps_run.run_alps_job` stops the
  run at that time even if ``Steps`` has not been reached (as in the last row,
  where 6.2 million of the 10 million sweeps were done), and the results are
  written all the same.
* If ``THERMALIZATION`` is omitted, ALPS takes a tenth of ``Steps`` (from its
  source). With few steps the cutoff of the expansion can be reached while
  thermalizing, and the application stops with ``nnonzero reached the maximum
  value``. Give ``THERMALIZATION`` and ``INITIAL_CUTOFF`` explicitly.
* ``SKIP=n`` measures once every ``n`` sweeps.
* ``seed`` is respected: the same seed gives the same sequence of
  configurations. What changes between runs is where ALPS stops, because it
  depends on the clock. The mean and the error are computed with complete bins,
  so two runs of the same seed agree up to the bins at the end: in 6 runs of
  seed 7 and 8, the energies agree in 4 to 6 digits and the number of
  measurements differs by 0.3%. When the sampling is not ergodic (sign problem
  with ``EPSILON=0``) a run that stops earlier can give a different result:
  this is the probable reason for the two runs of ``seed=1`` above, with 62485
  and 145925 measurements. Compare runs of different seeds, not only of the
  same one.
