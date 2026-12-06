"""The spin-1/2 site operators of the library must satisfy the su(2) algebra."""

import itertools

import numpy as np
import pytest

from qalma import build_spin_chain

SYSTEM = build_spin_chain(2)
SITE = list(SYSTEM.physical_sites)[0]


def _op(name):
    return SYSTEM.site_operator(name, SITE).to_qutip().full()


SX, SY, SZ = _op("Sx"), _op("Sy"), _op("Sz")
SPLUS, SMINUS = _op("Splus"), _op("Sminus")
SPIN = {"x": SX, "y": SY, "z": SZ}


def _commutator(a, b):
    return a @ b - b @ a


@pytest.mark.parametrize("name", ["x", "y", "z"])
def test_hermitian(name):
    op = SPIN[name]
    assert np.allclose(op, op.conj().T)


@pytest.mark.parametrize(
    "a,b,c",
    [("x", "y", "z"), ("y", "z", "x"), ("z", "x", "y")],
)
def test_commutation_relations(a, b, c):
    """[S_a, S_b] = i S_c for cyclic (a, b, c)."""
    assert np.allclose(_commutator(SPIN[a], SPIN[b]), 1j * SPIN[c])
    assert np.allclose(_commutator(SPIN[b], SPIN[a]), -1j * SPIN[c])


def test_ladder_operators():
    assert np.allclose(SPLUS, SX + 1j * SY)
    assert np.allclose(SMINUS, SX - 1j * SY)
    assert np.allclose(_commutator(SZ, SPLUS), SPLUS)
    assert np.allclose(_commutator(SPLUS, SMINUS), 2 * SZ)


def test_casimir():
    casimir = sum(m @ m for m in SPIN.values())
    assert np.allclose(casimir, 0.75 * np.eye(SX.shape[0]))


def test_spin_operators_on_different_sites_commute():
    other = list(SYSTEM.physical_sites)[1]
    for a, b in itertools.product("xyz", repeat=2):
        op_a = SYSTEM.site_operator("S" + a, SITE)
        op_b = SYSTEM.site_operator("S" + b, other)
        commutator = (op_a * op_b - op_b * op_a).to_qutip().full()
        assert np.allclose(commutator, 0)
