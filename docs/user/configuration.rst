Configuration
=============

Environment variables
---------------------

QALMA reads a few settings from environment variables **when the package is
imported**, so they have to be set before ``import qalma``:

.. list-table::
   :header-rows: 1
   :widths: 30 15 55

   * - Variable
     - Default
     - Meaning
   * - ``QALMA_TOLERANCE``
     - ``1.0e-14``
     - Numerical tolerance used to decide when coefficients and operators
       are zero or equal (``qalma.settings.QALMA_TOLERANCE``).

For example:

.. code-block:: bash

   QALMA_TOLERANCE=1e-12 python my_simulation.py

Other values of :mod:`qalma.settings`
-------------------------------------

* ``qalma.settings.DEFAULT_MAXIMUM_GIBBS_EXACT_PARTIAL_TRACE`` (8) is read every
  time it is needed, so it can be changed at any moment with
  ``qalma.settings.DEFAULT_MAXIMUM_GIBBS_EXACT_PARTIAL_TRACE = n``
  (see :doc:`states`).
* The modules copy ``qalma.settings.QALMA_TOLERANCE``,
  ``qalma.settings.DEFAULT_MAX_NUMBER_OF_FIELDS`` (6, the default
  ``numfields`` of :func:`qalma.meanfield.variational.variational_quadratic_mfa`),
  ``QALMA_INFER_ARITHMETICS`` and ``QALMA_ALLOW_OVERWRITE_BINDINGS`` when they
  are imported: assigning them afterwards has no effect. Only
  ``QALMA_TOLERANCE`` can be set from the environment. The last two are
  switches for the developers of the operator arithmetic, and are off.

QALMA itself runs serially. To use several cores, run independent
simulations (different models, sizes or parameters) as separate processes.

The test suite uses more variables: ``QALMA_ALLTESTS=1`` enables the
slower tests, ``QALMA_HEAVY_LOWLEVELTESTS=1`` the heavy tests of the low level
modules, and ``BENCHMARKS=1`` the performance benchmarks. For all of them,
``0``, ``false``, ``no``, ``off`` and the empty string mean off, and an unset
variable is off.

Logging
-------

QALMA does not configure logging. See the *Logging* section of the
:doc:`../quickstart` to enable its messages.

Optional dependencies
---------------------

The plotting helpers (:meth:`qalma.geometry.GraphDescriptor.draw` and
:func:`qalma.utils.draw_operator`) need `matplotlib`, which is installed
with the ``plot`` extra:

.. code-block:: bash

   pip install "qalma[plot]"

Public API and versioning
-------------------------

QALMA follows `semantic versioning <https://semver.org>`_. The public API
is made of the names exported by ``qalma`` and its subpackages (those listed
in their ``__all__``). Names starting with an underscore, and the contents
of :mod:`qalma.settings` other than the values documented above, are
implementation details and can change in any release.


Threads of the linear algebra library
-------------------------------------

QALMA does not start threads, but NumPy, SciPy and QuTiP call a BLAS/LAPACK
library (OpenBLAS or MKL) that does. The number of threads of that library can
change the time of a calculation by a large factor, in both directions:

* The large dense operations (products, diagonalizations and exponentials of
  matrices of about 500 rows or more, as in the exact reduction of Gibbs
  states of 9 or 10 sites) are faster with several threads.
* The short and frequent calls (the DMRG, the RPA and the n-body projections
  of up to 8 sites, which work with small matrices) do not gain from threads,
  and can be slower when the library uses more threads than the machine has
  physical cores.

The threads of **all** the BLAS libraries of the process add up. NumPy and
SciPy installed from ``pip`` wheels bring each its own OpenBLAS, and each one
starts as many threads as logical CPUs. In a desktop with 6 cores and 12
logical CPUs, the ground state of a chain of 12 sites with the DMRG took 0.3 s
with one pool of 12 threads, and 20 s with two pools of 12 threads. With
``conda`` packages NumPy and SciPy share one library, and in the machine
measured MKL chose by default the number of physical cores. These figures come
from two machines; the best value depends on the machine and the library.

As a rule, keep the total number of BLAS threads **at or below the number of
physical cores**. If you run several simulations at the same time on one
machine, the number of processes times the threads of each one should not
exceed the cores either.

To see the libraries loaded and their threads:

.. code-block:: bash

   python -c "import numpy, scipy, qutip; from threadpoolctl import threadpool_info as t; [print(p['filepath'], p['num_threads']) for p in t()]"

(``threadpoolctl`` is a separate package.) To limit them, set the variables
before the program starts, or use ``threadpoolctl`` inside it:

.. code-block:: bash

   OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 python my_simulation.py

.. code-block:: python

   from threadpoolctl import threadpool_limits

   with threadpool_limits(limits=4, user_api="blas"):
       ...  # the BLAS libraries use at most 4 threads here

The benchmarks of the repository record these threads in their results; see
``CONTRIBUTING.rst``.
