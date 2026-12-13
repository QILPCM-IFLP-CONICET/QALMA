"""Only the bond operators used by a term are built, and the result is the same."""

import numpy as np
import pytest
import qutip

from qalma import graph_from_alps_xml, model_from_alps_xml
from qalma.model import SystemDescriptor

LENGTH = 4


def _op(local, site):
    ident = qutip.qeye(2)
    return qutip.tensor([local if j == site else ident for j in range(LENGTH)])


def _ham(parms):
    graph = graph_from_alps_xml(name="open chain lattice", parms={"L": LENGTH, "a": 1})
    system = SystemDescriptor(graph, model_from_alps_xml(name="spin"), parms)
    return system, system.global_operator("Hamiltonian").to_qutip().full()


def test_exchange_x_and_biquadratic():
    """Jz SzSz + Jxy(1-a) (SxSx+SySy) + Jxy a 2SxSx + K (S.S)^2."""
    jz, jxy, alpha, kbq = 0.8, 0.6, 0.4, 0.3
    system, ham = _ham({"Jz": jz, "Jxy": jxy, "Alpha": alpha, "K0": kbq})
    sx, sy, sz = (qutip.sigmax() / 2, qutip.sigmay() / 2, qutip.sigmaz() / 2)
    expected = 0
    for i in range(LENGTH - 1):
        dot = sum(_op(s, i) * _op(s, i + 1) for s in (sx, sy, sz))
        expected = (
            expected
            + jz * _op(sz, i) * _op(sz, i + 1)
            + jxy
            * (1 - alpha)
            * (_op(sx, i) * _op(sx, i + 1) + _op(sy, i) * _op(sy, i + 1))
            + jxy * alpha * 2 * _op(sx, i) * _op(sx, i + 1)
            + kbq * dot * dot
        )
    assert np.allclose(ham, expected.full())
    # The operators of the model that the term does not use are not built
    built = {key[0] for key in system.operators["bond_operators"]}
    assert not built & {"hop", "fermion_hop", "boson_hop"}


@pytest.mark.parametrize("params", [{"Jz": 1.0}, {"Jz": 1.0, "Jxy": 0.5, "Alpha": 1.0}])
def test_unused_bond_operators_are_not_built(params):
    system, _ = _ham(params)
    built = {key[0] for key in system.operators["bond_operators"]}
    assert not built & {"hop", "fermion_hop", "boson_hop", "exchange"}
