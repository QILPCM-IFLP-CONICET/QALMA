"""The parameters of a system are read-only; ``with_parms`` changes them."""

import copy
import pickle

import numpy as np
import pytest

from qalma import build_system, build_system_from_dims


def _chain(length=4, **parms):
    return build_system("open chain lattice", "spin", L=length, **parms)


def _dense(system, name="Hamiltonian"):
    return system.global_operator(name).to_qutip().full()


@pytest.mark.parametrize(
    "modify",
    [
        lambda parms: parms.__setitem__("Jz", 2.0),
        lambda parms: parms.__delitem__("Jz"),
        lambda parms: parms.update(Jz=2.0),
        lambda parms: parms.setdefault("new", 1.0),
        lambda parms: parms.pop("Jz"),
        lambda parms: parms.popitem(),
        lambda parms: parms.clear(),
        lambda parms: parms.__ior__({"Jz": 2.0}),
    ],
)
def test_parameters_are_read_only(modify):
    system = _chain(Jz=1.0)
    before = dict(system.spec["parms"])
    with pytest.raises(TypeError, match="with_parms"):
        modify(system.spec["parms"])
    assert dict(system.spec["parms"]) == before


def test_parameters_copy_is_modifiable():
    system = _chain(Jz=1.0)
    parms = system.spec["parms"].copy()
    parms["Jz"] = 3.0
    assert parms["Jz"] == 3.0
    assert system.spec["parms"]["Jz"] == 1.0


@pytest.mark.parametrize("clone", [copy.copy, copy.deepcopy])
def test_parameters_stay_read_only_after_copying(clone):
    system = _chain(Jz=1.0)
    other = clone(system)
    assert other.spec["parms"] == system.spec["parms"]
    with pytest.raises(TypeError):
        other.spec["parms"]["Jz"] = 2.0


def test_parameters_stay_read_only_after_pickling():
    system = _chain(Jz=1.5)
    other = pickle.loads(pickle.dumps(system))
    assert other.spec["parms"]["Jz"] == 1.5
    with pytest.raises(TypeError):
        other.spec["parms"]["Jz"] = 2.0


def test_old_pickles_with_plain_parameters_are_loaded():
    """Systems pickled when the parameters were an ordinary dict."""
    system = _chain(Jz=1.5)
    state = pickle.loads(system.__getstate__())
    state["spec"]["parms"] = dict(state["spec"]["parms"])
    restored = _chain(Jz=1.0)
    restored.__setstate__(pickle.dumps(state))
    assert restored.spec["parms"]["Jz"] == 1.5
    with pytest.raises(TypeError):
        restored.spec["parms"]["Jz"] = 2.0


def test_with_parms_matches_a_system_built_from_scratch():
    system = _chain(Jz=1.0, Jxy=0.5)
    changed = system.with_parms(Jz=2.0)
    expected = _chain(Jz=2.0, Jxy=0.5)
    assert changed.spec["parms"]["Jz"] == 2.0
    assert changed.spec["parms"]["Jxy"] == 0.5
    assert changed.spec["parms"] == expected.spec["parms"]
    assert np.allclose(_dense(changed), _dense(expected))


def test_with_parms_does_not_touch_the_original():
    system = _chain(Jz=1.0)
    hamiltonian = system.global_operator("Hamiltonian")
    dense = _dense(system)
    changed = system.with_parms(Jz=3.0)
    assert not np.allclose(_dense(changed), dense)
    # The original keeps its parameters and its cached operator.
    assert system.spec["parms"]["Jz"] == 1.0
    assert system.global_operator("Hamiltonian") is hamiltonian
    assert np.allclose(_dense(system), dense)
    assert changed.global_operator("Hamiltonian") is not hamiltonian


def test_with_parms_shares_graph_model_and_sites():
    system = _chain(Jz=1.0)
    changed = system.with_parms(Jz=2.0)
    assert changed.spec["graph"] is system.spec["graph"]
    assert changed.spec["model"] is system.spec["model"]
    assert list(changed.sites) == list(system.sites)
    assert changed.dimensions == system.dimensions
    assert changed != system


def test_with_parms_without_changes_gives_an_equal_system():
    system = _chain(Jz=1.0)
    same = system.with_parms()
    assert same == system
    assert same is not system
    assert np.allclose(_dense(same), _dense(system))


def test_with_parms_sweep():
    system = _chain(Jz=1.0, Jxy=1.0)
    values = (0.0, 0.5, 2.0)
    for value in values:
        swept = system.with_parms(Jz=value)
        expected = _chain(Jz=value, Jxy=1.0)
        assert np.allclose(_dense(swept), _dense(expected))


def test_with_parms_accepts_a_dictionary_and_keywords():
    system = _chain(Jz=1.0, Jxy=1.0)
    changed = system.with_parms({"Jz": 2.0, "Jxy": 3.0}, Jxy=4.0)
    assert changed.spec["parms"]["Jz"] == 2.0
    # The keywords take precedence.
    assert changed.spec["parms"]["Jxy"] == 4.0


def test_with_parms_warns_about_unknown_names():
    system = _chain(Jz=1.0)
    with pytest.warns(UserWarning, match="Jzz"):
        changed = system.with_parms(Jzz=2.0)
    assert changed.spec["parms"]["Jzz"] == 2.0
    assert "Jzz" not in system.spec["parms"]


def test_with_parms_on_a_subsystem_keeps_its_sites():
    system = _chain(length=5, Jz=1.0)
    sites = frozenset(list(system.sites)[1:4])
    subsystem = system.subsystem(sites)
    changed = subsystem.with_parms(Jz=2.0)
    assert set(changed.sites) == set(sites)
    assert changed._root_sites == subsystem._root_sites
    assert changed.spec["parms"]["Jz"] == 2.0
    # The subsystem of the new system carries the new parameters too.
    assert changed.subsystem(frozenset(list(sites)[:2])).spec["parms"]["Jz"] == 2.0


def test_with_parms_with_given_sites():
    system = build_system_from_dims({"a": 2, "b": 3})
    with pytest.warns(UserWarning, match="callback"):
        changed = system.with_parms(callback=len)
    assert changed.dimensions == {"a": 2, "b": 3}
    assert changed.spec["parms"]["callback"] is len


def test_with_parms_in_the_qubit_representation():
    system = build_system("chain lattice", "spinless fermions", L=4, t=1, V=0.5, mu=0.0)
    assert system.qubit_representation
    changed = system.with_parms(V=2.0)
    expected = build_system(
        "chain lattice", "spinless fermions", L=4, t=1, V=2.0, mu=0.0
    )
    assert changed.qubit_representation
    assert list(changed.sites) == list(expected.sites)
    assert np.allclose(_dense(changed), _dense(expected))
