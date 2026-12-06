"""The labels ``"SX"``, ``"SY"``, ``"SZ"`` of Pauli strings are the spin operators."""

import numpy as np
import pytest

from qalma import build_spin_chain
from qalma.operators.pauli import PauliStringOperator, commutator_pauli

SYSTEM = build_spin_chain(3)
SITES = tuple(SYSTEM.sites)


def _dense(op):
    return op.to_qutip(SITES).full()


def _site_op(name, site):
    return SYSTEM.site_operator(name, site)


@pytest.mark.parametrize("label", ["SX", "SY", "SZ", "sx", "sy", "sz"])
def test_spin_label_is_the_site_operator(label):
    expected = _dense(_site_op("S" + label[1].lower(), SITES[1]))
    string = PauliStringOperator({SITES[1]: label}, 1.0, SYSTEM)
    assert np.allclose(_dense(string), expected)


@pytest.mark.parametrize("label", ["SX", "SY", "SZ"])
def test_spin_label_with_prefactor_and_other_sites(label):
    name = "S" + label[1].lower()
    string = PauliStringOperator({SITES[0]: label, SITES[2]: "Z"}, 3.0, SYSTEM)
    pauli_z = PauliStringOperator({SITES[2]: "Z"}, 1.0, SYSTEM)
    expected = 3.0 * _dense(_site_op(name, SITES[0])) @ _dense(pauli_z)
    assert np.allclose(_dense(string), expected)


PAULI_MATRICES = {
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}


@pytest.mark.parametrize("label", ["X", "Y", "Z"])
def test_pauli_labels_are_not_rescaled(label):
    """``"X"``, ``"Y"``, ``"Z"`` are the Pauli matrices, not the spin operators."""
    string = PauliStringOperator({SITES[0]: label}, 1.0, SYSTEM)
    assert string.prefactor == 1.0
    assert np.allclose(_dense(string), np.kron(PAULI_MATRICES[label], np.eye(4)))


@pytest.mark.parametrize(
    "a,b,c", [("SX", "SY", "SZ"), ("SY", "SZ", "SX"), ("SZ", "SX", "SY")]
)
def test_spin_labels_satisfy_su2(a, b, c):
    """[S_a, S_b] = i S_c, computed with Pauli strings."""
    site = SITES[0]
    s_a = PauliStringOperator({site: a}, 1.0, SYSTEM)
    s_b = PauliStringOperator({site: b}, 1.0, SYSTEM)
    s_c = PauliStringOperator({site: c}, 1.0, SYSTEM)
    comm = commutator_pauli(s_a, s_b)
    assert np.allclose(_dense(comm), 1j * _dense(s_c))


def test_invalid_label_raises():
    with pytest.raises(ValueError, match="invalid Pauli code"):
        PauliStringOperator({SITES[0]: "SW"}, 1.0, SYSTEM)
