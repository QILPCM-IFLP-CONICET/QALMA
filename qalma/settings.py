#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Created on Tue Sep 12 19:07:05 2023.

@author: mmatera <matera@fisica.unlp.edu.ar>
"""

import os
import os.path as osp

# import sys
# from pathlib import Path

# import pkg_resources


def get_srcdir():
    """Get the root directory of the source code."""
    filename = osp.normcase(osp.dirname(osp.abspath(__file__)))
    return osp.realpath(filename)


ROOT_DIR = get_srcdir()
LATTICE_LIB_FILE = f"{ROOT_DIR}/lib/lattices.xml"
MODEL_LIB_FILE = f"{ROOT_DIR}/lib/models.xml"

QALMA_INFER_ARITHMETICS = False
QALMA_ALLOW_OVERWRITE_BINDINGS = False
QALMA_TOLERANCE = float(os.environ.get("QALMA_TOLERANCE", "1.0e-14"))


# Mean field approximation parameters.
DEFAULT_MAX_NUMBER_OF_FIELDS = 6
# Maximum number of steps of the self-consistent loop that polishes the
# variational mean field. The loop stops at the tolerance, so the limit is paid
# only by states that converge slowly (close to an instability they need ~200).
DEFAULT_MAX_SELF_CONSISTENT_STEPS = 500
DEFAULT_MAXIMUM_GIBBS_EXACT_PARTIAL_TRACE = 8
# Size of the quadratic form from which the softest modes are found with a sparse
# eigensolver instead of a dense diagonalisation.
SPARSE_EIGENSOLVER_MIN_SIZE = 600
# Largest fraction of non-zero entries of the quadratic form for which the sparse
# eigensolver is used. Denser matrices (e.g. all-to-all couplings) are diagonalised
# densely: factorising them costs as much as a full diagonalisation.
SPARSE_EIGENSOLVER_MAX_DENSITY = 0.05

# Largest dimension of the Hilbert space of a block of sites for which the basis of
# operators invariant under a symmetry is built (the linear algebra costs as the
# sixth power of the dimension).
MAXIMUM_INVARIANT_BLOCK_DIMENSION = 32
