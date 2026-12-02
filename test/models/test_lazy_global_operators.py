"""Tests of the lazy evaluation of the global operators of a system."""

import copy
import pickle

import numpy as np
import pytest

from qalma import build_system

MODELS = {
    "spin": {"geometry_name": "open chain lattice", "model_name": "spin", "L": 3},
    "hubbard": {
        "geometry_name": "open chain lattice",
        "model_name": "fermion Hubbard",
        "L": 2,
    },
}


def evaluated(system):
    """The names that the system has evaluated, without evaluating more."""
    return {
        key
        for key in dict.keys(system.operators["global_operators"])
        if isinstance(key, str)
    }


def dense(operator):
    """The dense matrix of an operator."""
    return operator.to_qutip().full()


@pytest.fixture(params=sorted(MODELS))
def model_kwargs(request):
    """Arguments of ``build_system``."""
    return MODELS[request.param]


def test_building_a_system_evaluates_no_global_operator(model_kwargs):
    """The construction does not evaluate the operators of the model."""
    system = build_system(**model_kwargs)
    assert not dict.__len__(system.operators["global_operators"])


def test_global_operator_evaluates_only_the_requested_one(model_kwargs):
    """Requesting a global operator does not evaluate the others."""
    system = build_system(**model_kwargs)
    others = set(system.spec["model"].global_ops) - {"Hamiltonian"}
    assert system.global_operator("Hamiltonian") is not None
    assert "Hamiltonian" in evaluated(system)
    assert not others & evaluated(system)


def test_lazy_and_full_loading_agree(model_kwargs):
    """Each operator, evaluated alone, is the one of a system that evaluated
    all of them, and reading the whole cache evaluates all of them."""
    full = build_system(**model_kwargs)
    names = [
        name for name in full.operators["global_operators"] if isinstance(name, str)
    ]
    assert "Hamiltonian" in names
    for name in set(full.spec["model"].global_ops) - set(names):
        assert build_system(**model_kwargs).global_operator(name) is None
    for name in names:
        lazy = build_system(**model_kwargs)
        assert np.allclose(
            dense(lazy.global_operator(name)),
            dense(full.operators["global_operators"][name]),
        )


def test_copies_of_a_system_are_lazy(model_kwargs):
    """A copy does not carry the operators, and evaluates them again."""
    system = build_system(**model_kwargs)
    reference = dense(system.global_operator("Hamiltonian"))
    clone = copy.deepcopy(system)
    assert not dict.__len__(clone.operators["global_operators"])
    assert np.allclose(dense(clone.global_operator("Hamiltonian")), reference)


def test_unknown_global_operator_is_none(model_kwargs):
    """A name that is not an operator of the model gives ``None``."""
    system = build_system(**model_kwargs)
    assert system.global_operator("there is no such operator") is None


def test_evaluating_operators_does_not_change_the_model(model_kwargs):
    """The operators that cannot be evaluated are not removed from the model,
    which is shared, so a system equals its copies whenever they are made."""
    system = build_system(**model_kwargs)
    names = set(system.spec["model"].global_ops)
    early_copy = pickle.loads(pickle.dumps(system))
    len(system.operators["global_operators"])
    assert set(system.spec["model"].global_ops) == names
    assert system == early_copy
    assert system == pickle.loads(pickle.dumps(system))
