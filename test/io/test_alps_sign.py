"""Check for a sign problem, with the reference cases of ``checksign`` of ALPS.

The first eight cases are the ones of the test suite of ALPS 2.3.0
(``alps/model/tests/example8.C``) and the expected verdicts are the ones of
that file.
"""

import warnings

import pytest

from qalma.io.alps_sign import SignCheck, check_sign_problem
from qalma.meanfield.product_kernel import UnsupportedOperatorError
from qalma.model import build_system

ALPS_SCENARIOS = [
    ("SquareAntiferromagnet", "square lattice", {"J": 1}, False),
    ("FrustratedSquareDefaultCoupling", "frustrated square lattice", {"J": 1}, False),
    (
        "FrustratedSquarePositiveDiagonal",
        "frustrated square lattice",
        {"J": 1, "J_prima": 1},
        True,
    ),
    (
        "FrustratedSquareNegativeDiagonal",
        "frustrated square lattice",
        {"J": 1, "J_prima": -1},
        False,
    ),
    ("TriangularAntiferromagnet", "triangular lattice", {"J": 1}, True),
    ("ChainAntiferromagnet", "chain lattice", {"J": 1}, False),
    (
        "ChainAntiferromagnetInTransverseField",
        "chain lattice",
        {"J": 1, "Gamma": 1},
        True,
    ),
    (
        "ChainFerromagnetInTransverseField",
        "chain lattice",
        {"J": -1, "Gamma": 1},
        False,
    ),
]


def build(lattice, model, **parms):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build_system(lattice, model, **parms)


@pytest.mark.parametrize(
    "lattice,parms,expected",
    [case[1:] for case in ALPS_SCENARIOS],
    ids=[case[0] for case in ALPS_SCENARIOS],
)
def test_scenarios_of_alps(lattice, parms, expected):
    result = check_sign_problem(build(lattice, "spin", L=4, **parms))
    assert isinstance(result, SignCheck)
    assert result.has_sign_problem is expected
    assert bool(result) is expected
    assert bool(result.reason) is expected


def test_reasons():
    frustrated = check_sign_problem(build("triangular lattice", "spin", L=4, J=1))
    assert "frustrated" in frustrated.reason
    field = check_sign_problem(build("chain lattice", "spin", L=4, J=1, Gamma=1))
    assert "sites" in field.reason and "opposite" in field.reason


def test_j1_j2_chain_has_a_sign_problem():
    """The ``J1-J2`` chain is the case that motivates the check."""
    system = build("nnn chain lattice", "spin", L=6, J=1, J_prima=0.5)
    assert check_sign_problem(system).has_sign_problem
    assert not check_sign_problem(
        build("chain lattice", "spin", L=6, J=1)
    ).has_sign_problem


def test_odd_chain_is_frustrated_but_even_chain_is_not():
    assert check_sign_problem(build("chain lattice", "spin", L=5, J=1)).has_sign_problem
    assert not check_sign_problem(
        build("chain lattice", "spin", L=6, J=1)
    ).has_sign_problem
    assert not check_sign_problem(
        build("open chain lattice", "spin", L=5, J=1)
    ).has_sign_problem


def test_ferromagnet_is_never_frustrated():
    for lattice in ("triangular lattice", "chain lattice"):
        assert not check_sign_problem(
            build(lattice, "spin", L=5, J=-1)
        ).has_sign_problem


def test_hardcore_bosons_hop_without_a_sign_problem():
    system = build("triangular lattice", "hardcore boson", L=3, t=1, V=0.5)
    assert not check_sign_problem(system).has_sign_problem
    assert (
        check_sign_problem(
            build("chain lattice", "hardcore boson", L=4, t=-1)
        ).has_sign_problem
        is False
    )


def test_the_hamiltonian_can_be_given_as_an_operator():
    system = build("chain lattice", "spin", L=4, J=1)
    hamiltonian = system.global_operator("Hamiltonian")
    assert not check_sign_problem(hamiltonian).has_sign_problem


def test_isolated_bonds_and_decoupled_sites_have_no_problem():
    system = build("chain lattice", "spin", L=4, J=0, h=0.3)
    assert not check_sign_problem(system).has_sign_problem


def test_terms_of_three_sites_are_not_supported():
    system = build("single triangle", "chiral spin", J=1, Wilson=0.3)
    with pytest.raises(UnsupportedOperatorError, match="sites"):
        check_sign_problem(system)


@pytest.mark.parametrize(
    "alpha,expected", [(0, False), (0.5, False), (3, False), (-0.5, True)]
)
def test_mixed_signs_in_a_bond(alpha, expected):
    """A bond is stochastic if the elements in which both sites change have one sign.

    In ``spin``, ``Alpha`` adds the term that flips both spins, with matrix
    elements ``J * Alpha / 2`` next to the ones of the exchange (``J / 2``, positive
    for ``J > 0``), so the sign is mixed if ``Alpha`` is negative.
    """
    system = build("chain lattice", "spin", L=4, J=1, Alpha=alpha)
    result = check_sign_problem(system)
    assert result.has_sign_problem is expected
    if expected:
        assert "definite" in result.reason
