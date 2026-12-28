r"""Check for a sign problem before running a quantum Monte Carlo of ALPS.

The quantum Monte Carlo applications of ALPS 2.x (``loop``, ``dirloop_sse``,
``worm``, ...) sample the weights of :math:`e^{-\beta H}` in the local basis of
the model, and they only work if those weights are not negative after a change
of the sign of the basis states on the two sublattices. This module applies to
the Hamiltonian of a QALMA system the same test as the application
``checksign`` of ALPS 2.x (``alps/model/sign.h``):

1. In each bond, the nonzero matrix elements of :math:`H` between states in
   which both sites change must have all the same sign. If they are all
   positive, the bond is "antiferromagnetic": it needs a change of sign
   between its sites.
2. The same holds for the off-diagonal matrix elements of each site.
3. The change of signs has to be consistent along the loops of the graph:
   the graph (with the bonds that connect states) must not be frustrated, and
   the signs of the site terms must agree on the sites that are joined by a
   bond once the change is made.

The test depends on the basis. The basis of a QALMA system built from the
library of ALPS is the one of the model, which is the one that ALPS uses.
It is a sufficient condition for the absence of a sign problem in that basis
and not a necessary one (a model can have a sign problem in one basis and not
in another).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from qalma.meanfield.product_kernel import (
    UnsupportedOperatorError,
    _Extraction,
    _flatten,
)
from qalma.model import SystemDescriptor
from qalma.operators import Operator

__all__ = ["SignCheck", "check_sign_problem"]


@dataclass(frozen=True)
class SignCheck:
    """Result of :func:`check_sign_problem`."""

    #: True if the Monte Carlo of ALPS may have a sign problem.
    has_sign_problem: bool
    #: Why, if there is one. Empty otherwise.
    reason: str = ""

    def __bool__(self) -> bool:
        return self.has_sign_problem


def _sign_of_elements(values: np.ndarray, tolerance: float) -> Optional[int]:
    """Return +1 or -1 if the sign of the nonzero ``values`` is definite.

    The sign is the one that ALPS uses: +1 if the matrix elements of ``H`` are
    negative (the weights of the Monte Carlo are positive) and -1 if they are
    positive. Zero if there are no nonzero elements. None if there are both,
    or if one of them is not real.
    """
    if values.size == 0:
        return 0
    if np.any(np.abs(values.imag) > tolerance):
        return None
    real = values.real
    negative = bool(np.any(real < -tolerance))
    positive = bool(np.any(real > tolerance))
    if negative and positive:
        return None
    if negative:
        return 1
    return -1 if positive else 0


def _off_diagonal_one_site(matrix: np.ndarray) -> np.ndarray:
    mask = ~np.eye(matrix.shape[0], dtype=bool)
    return matrix[mask]


def _off_diagonal_two_sites(tensor: np.ndarray) -> np.ndarray:
    """Elements ``tensor[a, b, c, d]`` with ``a != c`` and ``b != d``.

    The layout is (row of the first site, row of the second site, column of
    the first site, column of the second site).
    """
    first_changes = ~np.eye(tensor.shape[0], dtype=bool)
    second_changes = ~np.eye(tensor.shape[1], dtype=bool)
    mask = first_changes[:, None, :, None] & second_changes[None, :, None, :]
    return tensor[mask]


def check_sign_problem(
    hamiltonian: Union[SystemDescriptor, Operator], tolerance: float = 1e-10
) -> SignCheck:
    """Check whether the Hamiltonian may have a sign problem for the Monte Carlo.

    This is the check of ``checksign`` of ALPS 2.x, on the Hamiltonian of a
    QALMA system (see the module documentation). It does not need ALPS.

    Parameters
    ----------
    hamiltonian : SystemDescriptor or Operator
        The system (its ``"Hamiltonian"`` is used) or the Hamiltonian.
    tolerance : float
        The matrix elements with a smaller absolute value are zero.

    Returns
    -------
    SignCheck
        ``has_sign_problem`` and the reason.

    Raises
    ------
    UnsupportedOperatorError
        If the Hamiltonian has terms of three or more sites, or a type of
        operator that cannot be flattened into blocks.
    """
    operator: Operator = (
        hamiltonian.global_operator("Hamiltonian")
        if isinstance(hamiltonian, SystemDescriptor)
        else hamiltonian
    )
    system = operator.system
    sites = list(system.sites)
    site_index = {name: pos for pos, name in enumerate(sites)}
    extraction = _Extraction(dict(system.dimensions), site_index)
    _flatten(operator, 1.0, extraction)

    one_site: Dict[int, np.ndarray] = {}
    bonds: Dict[Tuple[int, int], np.ndarray] = {}
    for block_sites, tensor in extraction.blocks:
        if len(block_sites) == 1:
            (site,) = block_sites
            one_site[site] = one_site.get(site, 0) + tensor
        elif len(block_sites) == 2:
            first, second = block_sites
            if first == second:
                raise UnsupportedOperatorError("A block acts twice on a site.")
            if first > second:
                tensor = tensor.transpose(1, 0, 3, 2)
                first, second = second, first
            key = (first, second)
            bonds[key] = bonds.get(key, 0) + tensor
        else:
            raise UnsupportedOperatorError(
                f"The Hamiltonian has a term of {len(block_sites)} sites. "
                "The Monte Carlo of ALPS only has terms of one and two sites."
            )

    site_sign: Dict[int, int] = {}
    for site, matrix in one_site.items():
        sign = _sign_of_elements(_off_diagonal_one_site(matrix), tolerance)
        if sign is None:
            return SignCheck(
                True,
                f"the off-diagonal elements of the site {sites[site]} "
                "do not have a definite real sign",
            )
        site_sign[site] = sign

    bond_sign: Dict[Tuple[int, int], int] = {}
    for (first, second), tensor in bonds.items():
        sign = _sign_of_elements(_off_diagonal_two_sites(tensor), tolerance)
        if sign is None:
            return SignCheck(
                True,
                f"the matrix elements of the bond {sites[first]}-{sites[second]} "
                "in which both sites change do not have a definite real sign",
            )
        if sign != 0:
            bond_sign[(first, second)] = sign

    return _frustration(sites, bond_sign, site_sign)


def _frustration(
    sites: List[str],
    bond_sign: Dict[Tuple[int, int], int],
    site_sign: Dict[int, int],
) -> SignCheck:
    """Look for loops in which the signs cannot be made consistent."""
    neighbors: Dict[int, List[Tuple[int, int]]] = {}
    for (first, second), sign in bond_sign.items():
        neighbors.setdefault(first, []).append((second, sign))
        neighbors.setdefault(second, []).append((first, sign))

    parity: Dict[int, int] = {}
    for start in sorted(neighbors):
        if start in parity:
            continue
        parity[start] = 1
        stack = [start]
        while stack:
            current = stack.pop()
            for other, sign in neighbors[current]:
                if other not in parity:
                    parity[other] = parity[current] * sign
                    stack.append(other)

    for (first, second), sign in sorted(bond_sign.items()):
        if sign * parity[first] * parity[second] < 0:
            return SignCheck(
                True,
                f"the bond {sites[first]}-{sites[second]} closes a loop that "
                "is frustrated (the signs of its bonds cannot be made negative)",
            )
        signs = site_sign.get(first, 0) * site_sign.get(second, 0)
        if signs * parity[first] * parity[second] < 0:
            return SignCheck(
                True,
                f"the off-diagonal terms of the sites {sites[first]} and "
                f"{sites[second]} have opposite signs once the signs of the "
                "sublattices are changed",
            )
    return SignCheck(False)
