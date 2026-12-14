"""Long-range interactions defined by <PAIRTERM>."""

import itertools

import numpy as np
import pytest

from qalma import graph_from_alps_xml, model_from_alps_xml
from qalma.geometry import GraphDescriptor
from qalma.model import SystemDescriptor
from qalma.settings import MODEL_LIB_FILE

# Three sites out of a line, so that the unit vectors have several components
POINTS = {"a": (0.0, 0.0), "b": (1.0, 0.0), "c": (0.5, 1.5)}


def _graph(types="000", **attrs):
    nodes = {
        name: {"type": t, "coords": np.array(POINTS[name]), **attrs.get(name, {})}
        for name, t in zip(POINTS, types)
    }
    return GraphDescriptor("three sites", nodes)


def _system(model, graph, **parms):
    model = model_from_alps_xml(name=model, parms={"Nmax": 2})
    return SystemDescriptor(graph, model, parms)


def _op(system, name, site):
    return system.site_operator(name, site).to_qutip(tuple(system.sites))


def _delta(src, dst):
    delta = np.zeros(3)
    delta[:2] = np.subtract(POINTS[dst], POINTS[src])
    return delta


def _hamiltonian(system):
    return system.global_operator("Hamiltonian").to_qutip(tuple(system.sites))


def test_dipolar():
    system = _system("dipolar spin", _graph(), Jdip=0.7, g=2.0)
    expected = 0
    for i, j in itertools.combinations(POINTS, 2):
        delta = _delta(i, j)
        r = np.linalg.norm(delta)
        dot_i, dot_j = (
            sum(c * _op(system, f"S{a}", s) for c, a in zip(delta / r, "xyz"))
            for s in (i, j)
        )
        scalar = sum(_op(system, f"S{a}", i) * _op(system, f"S{a}", j) for a in "xyz")
        expected += 0.7 * 4 / r**3 * (scalar - 3 * dot_i * dot_j)
    assert np.allclose(_hamiltonian(system).full(), expected.full())


@pytest.mark.parametrize(
    "template,parms,kernel",
    [
        ("coulomb density", {"Vc": 0.3}, lambda r: 0.3 / r),
        ("yukawa density", {"Vy": 0.3, "xi": 2}, lambda r: 0.3 * np.exp(-r / 2) / r),
    ],
)
def test_densities_with_site_charges(tmp_path, template, parms, kernel):
    """Charges from the node, from the site type and from the default."""
    model = _library(tmp_path, f'<PAIRTERM ref="{template}"/>', basis="boson")
    system = SystemDescriptor(_graph("011", c={"q": -2}), model, {"q1": 3, **parms})
    charges = {"a": 1, "b": 3, "c": -2}
    expected = sum(
        kernel(np.linalg.norm(_delta(i, j)))
        * charges[i]
        * charges[j]
        * _op(system, "n", i)
        * _op(system, "n", j)
        for i, j in itertools.combinations(POINTS, 2)
    )
    assert np.allclose(_hamiltonian(system).full(), expected.full())


def _library(tmp_path, terms, basis="spin"):
    """A model ``test`` with two site types of the same ``basis``."""
    text = open(MODEL_LIB_FILE, encoding="utf-8").read()
    sites = "".join(f'<SITEBASIS type="{t}" ref="{basis}"/>' for t in "01")
    model = f'<HAMILTONIAN name="test"><BASIS>{sites}</BASIS>{terms}</HAMILTONIAN>'
    end = text.rindex("</MODELS>")
    path = tmp_path / "models.xml"
    path.write_text(text[:end] + model + text[end:], encoding="utf-8")
    return model_from_alps_xml(filename=str(path), name="test", parms={"Nmax": 2})


def test_types_range_and_orientation(tmp_path):
    """The source is the site of ``sourcetype``, and far pairs are dropped."""
    model = _library(
        tmp_path,
        '<PAIRTERM source="i" target="j" sourcetype="1" targettype="0" rmax="1.2">'
        "dx*Sz(i)*Sx(j)</PAIRTERM>",
    )
    system = SystemDescriptor(_graph("010"), model)
    # Only a-b is in range: the source is b, so dx = -1
    expected = -_op(system, "Sz", "b") * _op(system, "Sx", "a")
    assert np.allclose(_hamiltonian(system).full(), expected.full())


def test_not_exchange_invariant(tmp_path):
    model = _library(tmp_path, "<PAIRTERM>Sz(i)*Sx(j)</PAIRTERM>")
    with pytest.raises(ValueError, match="exchange"):
        SystemDescriptor(_graph(), model).global_operator("Hamiltonian")


def test_subsystem_keeps_the_distances():
    system = _system("dipolar spin", _graph(), Jdip=1)
    sub = system.subsystem(frozenset(("a", "c")))
    assert np.isclose(
        _hamiltonian(sub).norm(),
        _hamiltonian(
            _system("dipolar spin", _graph().subgraph(frozenset("ac")), Jdip=1)
        ).norm(),
    )


def test_periodic_boundaries_are_rejected():
    graph = graph_from_alps_xml(name="chain lattice", parms={"L": 3, "a": 1})
    with pytest.raises(NotImplementedError):
        _system("dipolar spin", graph, Jdip=1).global_operator("Hamiltonian")


def test_automatic_layout_is_rejected():
    nodes = {name: {"type": "0", "coords": None} for name in "ab"}
    system = _system("dipolar spin", GraphDescriptor("g", nodes), Jdip=1)
    with pytest.raises(ValueError, match="position"):
        system.global_operator("Hamiltonian")


def test_hdf5_round_trip(tmp_path):
    # pylint: disable=import-outside-toplevel
    h5py = pytest.importorskip("h5py")
    from qalma.io.system import read_system, write_system

    system = _system("dipolar spin", _graph(a={"g": 2}), Jdip=0.7)
    with h5py.File(tmp_path / "s.h5", "w") as out:
        write_system(out.create_group("system"), system)
    with h5py.File(tmp_path / "s.h5", "r") as data:
        loaded = read_system(data["system"])
    assert np.allclose(_hamiltonian(loaded).full(), _hamiltonian(system).full())


@pytest.mark.parametrize(
    "model", ["coulomb boson Hubbard", "yukawa boson Hubbard", "dipolar spin"]
)
def test_library_models(model):
    graph = graph_from_alps_xml(name="open chain lattice", parms={"L": 3, "a": 1})
    system = _system(model, graph, Vc=1, Vy=1, Jdip=1)
    ham = _hamiltonian(system)
    assert ham.isherm and ham.norm() > 0


def test_charges_declared_in_the_vertices(tmp_path):
    path = tmp_path / "lattices.xml"
    path.write_text(
        """<LATTICES><GRAPH name="ions" vertices="2">
        <VERTEX id="a"><PARAMETER name="q" default="-2"/>
          <COORDINATE>0 0</COORDINATE></VERTEX>
        <VERTEX id="b"><COORDINATE>2 0</COORDINATE></VERTEX>
        </GRAPH></LATTICES>""",
        encoding="utf-8",
    )
    graph = graph_from_alps_xml(filename=str(path), name="ions")
    system = _system("coulomb boson Hubbard", graph, Vc=1, t=0)
    expected = -2 / 2 * _op(system, "n", "a") * _op(system, "n", "b")
    assert np.allclose(_hamiltonian(system).full(), expected.full())


def test_fermions(tmp_path):
    model = _library(
        tmp_path, '<PAIRTERM ref="coulomb density"/>', basis="spinless fermion"
    )
    system = SystemDescriptor(_graph(), model, {"Vc": 1})
    expected = sum(
        1 / np.linalg.norm(_delta(i, j)) * _op(system, "n", i) * _op(system, "n", j)
        for i, j in itertools.combinations(POINTS, 2)
    )
    assert np.allclose(_hamiltonian(system).full(), expected.full())
