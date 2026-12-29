.. _mps_ground_state:

Ground states as matrix product states
======================================

.. contents::
   :depth: 2
   :local:

Overview
--------

.. note::

   The MPS ground-state operator is experimental: its interface may change
   in future releases.

:class:`~qalma.mps.gs_operator.MPSGSOperator` is a density operator
:math:`\rho = |\psi_0\rangle\langle\psi_0|`, where :math:`|\psi_0\rangle` is
the ground state of a Hamiltonian :math:`H`. The state is never built as a
dense matrix. It is stored as a matrix product state (MPS) computed with a
two-site DMRG :cite:p:`White1992,Schollwock2011`, so it can describe systems that are far beyond exact
diagonalization, as long as their entanglement is moderate (typically
one-dimensional or quasi-one-dimensional systems).

It behaves like the other states of QALMA:
:meth:`~qalma.mps.gs_operator.MPSGSOperator.expect` and
:meth:`~qalma.mps.gs_operator.MPSGSOperator.partial_trace` work with any
operator, the arithmetic of density operators is available, and the reduced
states are :class:`~qalma.operators.states.block.BlockDensityOperator`
objects, so they can be used everywhere a reduced state is needed (for
instance, as a reference for the reductions of Gibbs states in :doc:`rpa`).

Two differences with :class:`~qalma.operators.states.gibbs.GibbsDensityOperator`
are worth keeping in mind:

* ``MPSGSOperator`` is a *sibling* of ``GibbsDensityOperator``, not a
  subclass. A pure state has no finite generator :math:`K` with
  :math:`\rho \propto e^{-K}`, so the attribute ``k`` does not exist and
  ``logm`` raises ``NotImplementedError``.
* The ground state is assumed to be **non-degenerate**. For a degenerate
  ground-state manifold the limit :math:`\beta\to\infty` of the Gibbs state is
  a mixture over the manifold, which this class does not represent.

Quick start
-----------

.. code-block:: python

   from qalma import build_system
   from qalma.mps import MPSGSOperator

   system = build_system("open chain lattice", "spin", L=12)
   H = system.global_operator("Hamiltonian")

   rho = MPSGSOperator(H, chi_max=32)
   print(rho.energy)      # -5.14209063   (exact: -5.14209063)
   print(rho)             # MPSGSOperator(12 sites, max bond=32, E0=-5.1420906)

The DMRG runs lazily, the first time the state is needed (here, when
``rho.energy`` is read). Call :meth:`~qalma.mps.gs_operator.MPSGSOperator.solve`
to run it explicitly, or to run it again with other options.

Expectation values of operators of any support are computed from the MPS:

.. code-block:: python

   Sz = lambda i: system.site_operator("Sz", f"1[{i}]")

   rho.expect(Sz(0) * Sz(1))     # -0.21876
   rho.expect(Sz(0) * Sz(2))     #  0.06609
   rho.expect(Sz(0) * Sz(5))     # -0.04308
   rho.expect(H)                 # -5.14209063

Reduced states of a few sites are
:class:`~qalma.operators.states.block.BlockDensityOperator` objects:

.. code-block:: python

   reduced = rho.partial_trace(frozenset({"1[0]", "1[1]"}))
   reduced.to_qutip(("1[0]", "1[1]"))      # 4x4 density matrix

How the observables are evaluated
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``expect`` splits the observable into terms. A term that is a product of local
operators (a scalar, a local operator, a product of operators on different
sites, or a Pauli string) is contracted with the MPS directly, site by site.
Its cost grows linearly with the distance along the chain between the first and
the last site where it acts, and does not depend on how many operators it has:
a correlation between two distant sites, or a string over fifty sites, costs the
same as a local observable.

Any other term (for instance, an operator given as a matrix over several sites)
uses the reduced state of the sites it acts on. The cost of a reduced state
grows exponentially with the number of sites kept (a dense
:math:`d^{|A|}\times d^{|A|}` matrix is built), and linearly with the distance
along the chain between the first and the last of them. For those terms, reduce
the problem to few-body observables.

Order of the sites along the chain
----------------------------------

An MPS is a chain, but the sites of a QALMA system are labelled by names.
By default, the chain follows the **natural** order of the names, where the
numbers are compared by their value: ``"1[2]"`` comes before ``"1[10]"``. If
the order of the system was chosen with the argument ``site_order`` of
:func:`~qalma.model.build_system` (see :ref:`site_order`), the chain follows
the order of ``system.sites``.

The argument ``permutation`` of the state sets another order. It takes a list
with the names of the sites, or a list of integers:

.. code-block:: text

   permutation[p] = i      # position p of the chain holds the i-th site
                           # (in lexicographic order of the names)

With ``permutation="auto"``, the order is computed from the couplings of the
Hamiltonian, so that the sites that interact strongly are close along the
chain::

   rho = MPSGSOperator(H, permutation="auto", chi_max=32)

The attribute ``order`` of the state shows the order in use. The automatic
order is a heuristic (see :ref:`site_order`), meant for spins and bosons; for
fermions, use ``site_order`` (:ref:`mps_fermions`).

The order matters for the cost and the accuracy, not for the result: two
orders give the same state if the bond dimension is large enough. For an
open chain of 40 spins with ``chi_max=32``:

.. code-block:: python

   system = build_system("open chain lattice", "spin", L=40)
   H = system.global_operator("Hamiltonian")
   lexicographic = sorted(system.sites)     # "1[0]", "1[10]", "1[11]", ...

   MPSGSOperator(H, chi_max=32)                              # E0 = -17.54147207
   MPSGSOperator(H, permutation=lexicographic, chi_max=32)   # E0 = -17.48637053

With the natural order the DMRG converges in 5 sweeps (about 8 s on a laptop)
with a truncation error of :math:`3\times10^{-8}`. With the lexicographic
order it does not converge in 10 sweeps (about 45 s), with a truncation error
of :math:`5\times10^{-4}`, and the energy is wrong in the second decimal.
The reason is that terms between sites that are neighbours in the lattice but
far apart in the chain increase the bond dimension of the MPO between them, and
that the entanglement across the cuts of the chain is larger.

For lattices in two dimensions, the order should minimize the number of
lattice bonds that cross every cut of the chain. For an :math:`L\times W`
lattice, this means to run along the longer side so that a cut crosses the
shorter one. For example, for the ``"open square lattice"`` with ``L=4`` and
``W=3``, whose sites are named ``"1[x, y]"``, the natural order runs over
the columns of three sites, which is a good choice, while a *snake* that runs
over the rows of four sites is slightly worse. Both give the exact energy
``-6.69168019`` with ``chi_max=64``, but with ``chi_max=32`` the column
order has an error of :math:`10^{-4}` and converges in 3 sweeps, while the
snake has an error of :math:`7\times10^{-4}` and does not converge in 30 sweeps.
The natural order is a good choice when the first coordinate runs along the
longer side; otherwise, use ``permutation="auto"``. For example, for spins on
a 4x10 lattice with ``chi_max=32`` and six sweeps, the automatic order gives
an energy of ``-23.97`` and the natural one ``-22.80``. When in doubt, compare
a few orders on a small instance of the problem.

Controlling the accuracy
------------------------

The accuracy is controlled by the maximum bond dimension ``chi_max`` (default
64) and by the options of the DMRG, passed through ``dmrg_options`` or as
keyword arguments of ``solve``:

``max_sweeps`` (30)
   Maximum number of sweeps.

``tol`` (``1e-10``)
   The DMRG stops when the energy changes less than this between sweeps.

``cutoff`` (``1e-12``)
   Weight that can be discarded at every bond before applying ``chi_max``.

``chi_init`` (4), ``seed``
   Bond dimension and random seed of the initial state.

``mps0``
   Initial state, as an :class:`~qalma.mps.mps.MPS`.

``mpo_tol`` (``1e-12``)
   Accuracy of the MPO of the Hamiltonian, see :ref:`mps_long_range`.

After the DMRG runs, ``rho.energy`` is the energy of the state and
``rho.dmrg_info`` is a dictionary with ``energies`` (one per sweep),
``converged``, ``sweeps``, ``max_truncation`` (the largest discarded weight in
the last sweep) and ``bond_dims``. A warning is logged if the DMRG does not
converge.

.. code-block:: python

   rho = MPSGSOperator(H, chi_max=32,
                       dmrg_options={"max_sweeps": 10, "tol": 1e-8})
   rho.solve()
   rho.dmrg_info["converged"], rho.dmrg_info["max_truncation"]

Check the truncation error and the convergence of the energy with
``chi_max`` before trusting a result. The truncation error is a good indicator
for the error of local observables, but it is not a bound for the error of the
energy in a state that did not converge. As a reference, with
``chi_max=32`` the energy of the open 4x3 lattice above has an error of
:math:`10^{-4}` and a truncation of :math:`2\times10^{-5}`; with
``chi_max=64``, which is exact for 12 spins, the error is of the order of
the round-off.

.. _mps_long_range:

Long-range interactions
-----------------------

The bond dimension of the MPO is what limits the cost of the DMRG for
Hamiltonians that couple many pairs of sites, like the ones built with
``<PAIRTERM>``, or fermionic ones. The two-body terms are compressed together: the number of
channels on a bond is the rank of the couplings between the sites on its two
sides (see :func:`~qalma.mps.mpo.build_mpo`). It stays small for uniform or
exponentially decaying couplings, and grows slowly with the length of the chain
for smooth ones: for the dipolar model on an open chain of 40 spins it is 35.

Small singular values can also be dropped, which gives an approximate MPO with a
smaller bond dimension. ``mpo_tol`` is the threshold relative to the largest
singular value of each bond. For that dipolar chain, ``mpo_tol=1e-5`` reduces
the bond dimension to 17 and changes the ground state energy by about
:math:`6\times10^{-6}`:

.. code-block:: python

   rho = MPSGSOperator(H, chi_max=32, dmrg_options={"mpo_tol": 1e-5})

Products of local operators on three or more sites, like the Jordan-Wigner
strings of the fermions, are compressed too: terms that start or end alike
share channels. For the Hubbard model on an open 10x4 lattice, the bond
dimension is 33. Only the terms on three or more sites given as dense matrices
keep their own channels.

.. _mps_bring_your_own:

Bringing your own MPS
---------------------

The DMRG of QALMA is plain: it works with numpy only, does not use
symmetries, and is meant for moderate bond dimensions. If you have a state
computed with a dedicated code, build an :class:`~qalma.mps.mps.MPS` from its
tensors and wrap it with
:meth:`~qalma.mps.gs_operator.MPSGSOperator.from_mps`. The tensors have the
shape ``(chi_left, d, chi_right)``, with ``chi_left = 1`` in the first one and
``chi_right = 1`` in the last one, and the position along the chain follows
the same ``permutation`` as before:

.. code-block:: python

   import numpy as np
   from qalma.mps import MPS, MPSGSOperator

   system = build_system("open chain lattice", "spin", L=12)
   H = system.global_operator("Hamiltonian")

   # Here, all the spins in the same state. Use the tensors of your DMRG code.
   tensors = [np.array([1.0, 0.0]).reshape(1, 2, 1) for _ in range(12)]
   mps = MPS(tensors)
   order = [f"1[{i}]" for i in range(12)]   # site names, in the order of the MPS
   rho = MPSGSOperator.from_mps(mps, system, permutation=order, hamiltonian=H)

``MPS.from_dense`` builds an MPS from a state vector, which is useful for
tests on small systems. The local dimensions of the MPS are checked against
the system.

.. _mps_fermions:

Fermions
--------

The fermionic models whose sites are products of two-level modes (spinless
fermions, the Hubbard model, Kondo lattices) are mapped to qubits with the
Jordan-Wigner transformation :cite:p:`JordanWigner1928,Lieb.1961` when the system is built, and their operators are
sums of Pauli strings (see :doc:`models`). ``MPSGSOperator`` works with them as
with any other spin system, since the MPS lives on those qubits: the ground state of
the qubit Hamiltonian is the ground state of the fermions. A lattice site of the
Hubbard model, for example, becomes two sites, ``"1[0]:Nup"`` and
``"1[0]:Ndown"``, and the argument ``permutation`` orders them along the chain
like any other site.

.. code-block:: python

   from qalma.operators.pauli import fermion_annihilation, fermion_creation

   system = build_system("open chain lattice", "spinless fermions",
                         L=32, t=1, V=0, mu=0.3)
   H = system.global_operator("Hamiltonian")

   rho = MPSGSOperator(H, chi_max=32)
   rho.energy        # -25.0365941   (free fermions, exact: -25.0365944)

   c_dag = fermion_creation(system, "1[2]")
   c = fermion_annihilation(system, "1[27]")
   rho.expect(c_dag * c)    # 0.014918   (exact: 0.014907)

The expectation value of :math:`c^\dagger_2 c_{27}` is a Pauli string with a string
of :math:`\sigma^z` over the 24 sites in between, and the evaluation takes about
0.01 s. For free fermions the exact solution is the filling of the
single-particle levels with negative energy, which is what the numbers in
parentheses are. The notebook :doc:`../examples/example_mps_ground_state` shows
the comparison, and also a Hubbard chain checked against exact diagonalization.

Some points to keep in mind:

* **Long strings are not a problem for the evaluation, but they cost bond
  dimension.** Terms that are products of local operators are never written as
  dense matrices over their support: the MPO is built from their local
  factors and the expectation values are contracted with the MPS. But every
  independent string that crosses a cut adds a channel to the MPO. The hopping
  between the ends of a periodic ring is a string over the whole ring, and in
  two dimensions the bonds between sites that are not neighbours in the
  Jordan-Wigner order are strings as long as their distance in that order.
  This is one more reason to prefer open boundaries.
* **The order of the sites does not change the result.** The signs of the
  fermions are in the operators, and the qubits commute. The argument
  ``permutation`` changes only the cost, not the state. For a Hubbard chain of
  4 sites, three different orders give the same energy to :math:`10^{-14}`.
  The order used by the Jordan-Wigner transformation is fixed when the system
  is built.
* **Use the same order for the Jordan-Wigner strings and for the MPS.** The
  state of the qubits is more entangled when the two orders differ. Choose
  the order when the system is built, with ``site_order``
  (:ref:`site_order`), and do not set ``permutation``::

     system = build_system("open square lattice", "fermion Hubbard",
                           L=5, W=2, t=1, U=4, mu=2, site_order="auto")

  In this lattice, the default order of the Jordan-Wigner transformation runs
  along the longer side. With ``chi_max=24`` and six sweeps, the energy is
  ``-26.263`` with ``site_order="auto"``, and ``-26.049`` without it.
* **The number of particles is not fixed.** The DMRG looks for the ground
  state in the whole Fock space, and the sector is selected by the chemical
  potential ``mu`` of the Hamiltonian.
* **The ground state must be non-degenerate.** In fermionic models this
  fails more often than in spin models: free fermions have a zero mode on an
  open chain with an odd number of sites and ``mu = 0``, and the Hubbard model
  away from half filling has degenerate spin multiplets. The DMRG then
  converges to some state of the manifold, or to a superposition of
  them. Check the gap with exact diagonalization on a small instance.
* **Models that are not mapped to qubits.** If the sites are not products of
  two-level modes (the constrained basis of the t-J model, for instance),
  QALMA builds the operators as if they commuted and emits a
  ``FermionicSignWarning``. ``MPSGSOperator`` uses the Hamiltonian as it
  receives it, so the approximation is inherited.

Relation with Gibbs states
--------------------------

At low temperatures, the reduced state of a Gibbs state tends to the one of
the ground state. This can be used to validate a reduction of a Gibbs state
(see :doc:`rpa`) at large :math:`\beta`, or the other way around. For the
bond term :math:`S^z_3 S^z_4` of an open chain with 8 sites:

.. code-block:: python

   from qalma.operators.states import GibbsDensityOperator

   system = build_system("open chain lattice", "spin", L=8)
   H = system.global_operator("Hamiltonian")
   obs = system.site_operator("Sz", "1[3]") * system.site_operator("Sz", "1[4]")
   sites = frozenset({"1[3]", "1[4]"})

   gs = MPSGSOperator(H, permutation=[f"1[{i}]" for i in range(8)])
   gs.partial_trace(sites).expect(obs)               # -0.103069

   for beta in (1, 2, 4, 8, 16, 32):
       gibbs = GibbsDensityOperator((beta * H).simplify())
       gibbs.partial_trace(sites).expect(obs)

.. list-table::
   :header-rows: 1
   :widths: 20 40

   * - :math:`\beta`
     - :math:`\langle S^z_3 S^z_4\rangle`
   * - 1
     - -0.06822
   * - 2
     - -0.11350
   * - 4
     - -0.13136
   * - 8
     - -0.11351
   * - 16
     - -0.10359
   * - 32
     - -0.10307
   * - ground state
     - -0.10307

The correlation is not monotonic in :math:`\beta`: its magnitude has a
maximum around :math:`\beta = 4` and then decreases towards the
ground-state value, so a comparison at a single moderate :math:`\beta` can be
misleading.

Saving and loading
------------------

The state can be stored in HDF5 files, alone or inside mixtures and
containers, with :func:`~qalma.io.save_operators`:

.. code-block:: python

   from qalma.io import load_operators, save_operators

   save_operators("ground_state.h5", {"rho": rho, "H": H})
   loaded = load_operators("ground_state.h5")["rho"]

The file holds the tensors of the MPS, the order of the sites, the
Hamiltonian and the diagnostics of the DMRG, so the loaded state is
identical to the stored one, and no dense matrix is written: a state of 24
spins with ``chi_max=16`` takes about 240 kB. Nothing is stored as a
Python pickle, so the file can be opened without ``allow_pickle``.

A state whose DMRG did not run yet is stored with the Hamiltonian only, and the
DMRG runs when the loaded state is needed. Give a ``seed`` in
``dmrg_options`` if you want the same initial state, since otherwise it is
random. The option ``mps0`` is not stored: ``save_operators`` warns about it
with an ``IncompleteStateWarning``. The layout is described in
:doc:`hdf5_format`.

Limitations
-----------

* The ground state must be non-degenerate (see above).
* The DMRG is plain, with no symmetries, no subspace expansion and no noise.
  For orientation, an open chain of 40 spins with ``chi_max=32`` takes about
  8 s, while a 6x4 open square lattice with ``chi_max=64`` takes minutes and
  did not converge in 12 sweeps. For two-dimensional systems of that size,
  or larger, compute the state with a dedicated code and wrap it with
  ``from_mps``.
* Periodic boundary conditions are legitimate but expensive for an MPS, since
  they double the entanglement across every cut and add a long-range term
  to the MPO. Prefer open boundaries when you can.
* ``to_qutip`` and ``to_qutip_operator`` return dense matrices and refuse to
  work with more than ``MPSGSOperator.MAX_DENSE_SITES`` sites (10 by default).
  Products of the state with operators, and sums with states of other types,
  fall back to this dense representation, so they are meant for small
  systems. Scaling by a positive number, ``rho / 2`` and ``rho + rho`` keep
  the MPS.
* Fermionic models are supported when QALMA maps them to qubits (see
  :ref:`above <mps_fermions>`); the models that it builds without fermionic signs
  keep that approximation.

Hamiltonians with complex terms
-------------------------------

The DMRG and the contraction of the expectation values do not assume that the
Hamiltonian is real. As a check, ``test/mps/test_skyrmion_triangular.py``
builds the spin-1/2 Heisenberg antiferromagnet on the open triangular lattice
with in-plane Dzyaloshinskii-Moriya interaction and a perpendicular field, the
model that :cite:t:`Corte2026` solve with DMRG to study quantum
antiferromagnetic skyrmions, and compares the energy, the magnetization and the
scalar chirality of the elementary triangles (an operator on three sites) with
exact diagonalization on a 3 x 3 lattice. The paper uses lattices of
12 x 12 to 20 x 20 sites, which need much larger bond dimensions than this
pure NumPy implementation is meant for: for those sizes, bring your own MPS
(see :ref:`above <mps_bring_your_own>`).

.. seealso::

   :doc:`/api/mps`, :doc:`states`, :doc:`rpa`,
   :doc:`../examples/example_mps_ground_state`
