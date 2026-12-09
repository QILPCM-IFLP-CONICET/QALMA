"""The Wilson term of ``spin loop`` is the triple product of spins."""

import numpy as np

from qalma import build_system


def test_spin_loop_wilson_matches_chiral_spin():
    kw = {"L": 3, "a": 1}
    s1 = build_system("square lattice with loop", "spin loop", Wilson=1, **kw)
    s2 = build_system("square lattice with loop", "chiral spin", Wilson2=1, **kw)
    h1 = s1.global_operator("Hamiltonian").to_qutip()
    h2 = s2.global_operator("Hamiltonian").to_qutip()
    assert abs(h1.tr()) < 1e-10
    assert h1.norm() > 1e-3
    assert np.linalg.norm((h1 - h2).full()) < 1e-10
