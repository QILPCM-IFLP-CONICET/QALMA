"""Long-range interactions defined by <PAIRTERM>."""

import itertools

import numpy as np
import pytest
import qutip

from qalma import graph_from_alps_xml, model_from_alps_xml
from qalma.geometry import GraphDescriptor
from qalma.model import SystemDescriptor, _minimal_images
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


def _periodic_pairs(system):
    """Terms of the Hamiltonian, as {pair of sites: matrix}."""
    term = system.global_operator("Hamiltonian")
    terms = getattr(term.flat(), "terms", (term,))
    matrices = {}
    for t in terms:
        block = tuple(sorted(t.acts_over()))
        matrices[block] = matrices.get(block, 0) + t.to_qutip(block).full()
    return matrices


@pytest.mark.parametrize(
    "lattice,parms",
    [
        ("chain lattice", {"L": 4}),
        ("square lattice", {"L": 3, "W": 4}),
        ("triangular lattice", {"L": 4, "W": 3}),
        ("honeycomb lattice", {"L": 3, "W": 3}),
        ("Kagome lattice", {"L": 3, "W": 3}),
        ("ladder", {"L": 4, "W": 3}),
    ],
)
def test_pairs_in_range_are_the_bonds(tmp_path, lattice, parms):
    """A short range pair term couples the bonds, also through the boundary."""
    graph = graph_from_alps_xml(name=lattice, parms={**parms, "a": 1, "b": 1})
    bonds = {tuple(sorted(edge)) for edges in graph.edges.values() for edge in edges}
    # In these lattices the bonds are all the pairs up to this distance
    length = 2**0.5 if lattice == "ladder" else 1.0
    if lattice == "honeycomb lattice":
        length = 3**-0.5
    elif lattice == "Kagome lattice":
        length = 0.5
    model = _library(tmp_path, f'<PAIRTERM rmax="{length}">Sz(i)*Sz(j)</PAIRTERM>')
    matrices = _periodic_pairs(SystemDescriptor(graph, model))
    assert set(matrices) == bonds
    sz = np.diag([0.25, -0.25, -0.25, 0.25])
    for matrix in matrices.values():
        assert np.allclose(matrix, sz)


def test_periodic_chain_distances(tmp_path):
    graph = graph_from_alps_xml(name="chain lattice", parms={"L": 5, "a": 1})
    model = _library(tmp_path, "<PAIRTERM>1/r*Sz(i)*Sz(j)</PAIRTERM>")
    system = SystemDescriptor(graph, model)
    sz = np.diag([0.25, -0.25, -0.25, 0.25])
    matrices = _periodic_pairs(system)
    assert len(matrices) == 10
    for (i, j), matrix in matrices.items():
        separation = abs(int(i[-2]) - int(j[-2]))
        assert np.allclose(matrix, sz / min(separation, 5 - separation))


def test_periodic_antipodal_images_are_averaged():
    graph = graph_from_alps_xml(name="square lattice", parms={"L": 4, "a": 1})
    system = _system("dipolar spin", graph, Jdip=1)
    matrices = _periodic_pairs(system)
    spins = [
        _system("dipolar spin", graph, Jdip=1).site_operator(f"S{axis}", "1[0, 0]")
        for axis in "xyz"
    ]
    sx, sy, sz = (op.to_qutip(("1[0, 0]",)).full() for op in spins)
    xx, yy, zz = (np.kron(s, s) for s in (sx, sy, sz))
    # Four images at distance 2 sqrt(2): the averages of nx ny vanish
    expected = (xx + yy + zz - 1.5 * (xx + yy)) / 8**1.5
    assert np.allclose(matrices[("1[0, 0]", "1[2, 2]")], expected)


def test_periodic_translation_invariance():
    graph = graph_from_alps_xml(name="triangular lattice", parms={"L": 4, "W": 3})
    matrices = _periodic_pairs(_system("dipolar spin", graph, Jdip=1))

    def shifted(name, dx, dy):
        x, y = (int(v) for v in name[2:-1].split(","))
        return f"1[{(x + dx) % 4}, {(y + dy) % 3}]"

    for (i, j), matrix in matrices.items():
        for dx, dy in ((1, 0), (0, 1), (2, 2)):
            block = (shifted(i, dx, dy), shifted(j, dx, dy))
            # both sites carry the same operators: the order does not matter
            assert np.allclose(matrices[tuple(sorted(block))], matrix)


def test_unknown_periodic_convention(tmp_path):
    model = _library(tmp_path, '<PAIRTERM periodic="fft">Sz(i)*Sz(j)</PAIRTERM>')
    graph = graph_from_alps_xml(name="chain lattice", parms={"L": 3, "a": 1})
    with pytest.raises(ValueError, match="periodic"):
        SystemDescriptor(graph, model).global_operator("Hamiltonian")


def test_minimal_images_on_oblique_cells():
    rng = np.random.default_rng(3)
    # A very skewed cell: rounding the fractional coordinates is not enough
    periods = np.array([[12.0, 0.0, 0.0], [1.5, 1.5 * 3**0.5, 0.0]])
    shifts = np.array(list(itertools.product(range(-20, 21), repeat=2))) @ periods
    for delta in rng.uniform(-12, 12, size=(50, 3)):
        best = np.linalg.norm(delta + shifts, axis=1).min()
        for image in _minimal_images(delta, periods):
            assert np.isclose(np.linalg.norm(image), best)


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


# ---------------------------------------------------------------- Ewald
COULOMB_EWALD = (
    '<PAIRTERM periodic="ewald" kernel="coulomb"><PARAMETER name="Vc" default="1"/>'
    '<SITEPARAMETER name="q" default="1"/>Vc*q(i)*q(j)/r*n(i)*n(j)</PAIRTERM>'
)
CUBE = {"name": "simple cubic lattice", "parms": {"L": 2, "a": 1}}


def _diagonal(system, state):
    """Expectation of the Hamiltonian in a product state of basis vectors."""
    sites = tuple(system.sites)
    ham = system.global_operator("Hamiltonian").to_qutip(sites)
    ket = qutip.tensor(
        *(qutip.basis(dim, level) for dim, level in zip(ham.dims[0], state))
    )
    return float((ket.dag() * ham * ket).real)


def test_ewald_madelung_constant(tmp_path):
    """Rock salt: the energy per ion is -alpha/2 with alpha = 1.747565."""
    graph = graph_from_alps_xml(**CUBE)
    for name, node in graph.nodes.items():
        node["q"] = (-1) ** int(sum(node["coords"]))
    model = _library(tmp_path, COULOMB_EWALD, basis="boson")
    system = SystemDescriptor(graph, model, {"Nmax": 1})
    energy = _diagonal(system, [1] * len(graph.nodes))
    assert np.isclose(energy / len(graph.nodes), -1.747565 / 2, atol=1e-5)


def test_ewald_dipolar_surface_terms(tmp_path):
    """Spins along z in a simple cubic cell: zero with vacuum outside, and
    -(4 pi / 3 V) sum_ab <K_aa> with a metallic surrounding."""
    graph = graph_from_alps_xml(**CUBE)
    sites = len(graph.nodes)
    volume = 8.0
    energies = {}
    for surface in ("vacuum", "tinfoil"):
        term = (
            f'<PAIRTERM ref="dipolar" periodic="ewald" kernel="dipolar" '
            f'surface="{surface}"/>'
        )
        system = SystemDescriptor(graph, _library(tmp_path, term), {"Jdip": 1, "g": 1})
        energies[surface] = _diagonal(system, [0] * sites)
    pairs = sites * (sites - 1) / 2 * 0.25
    selfs = sites * 0.75 / 2
    assert abs(energies["vacuum"]) < 1e-8
    expected = -4 * np.pi / (3 * volume) * (pairs + selfs)
    assert np.isclose(energies["tinfoil"], expected)


def test_ewald_requires_three_periodic_directions(tmp_path):
    model = _library(tmp_path, COULOMB_EWALD, basis="boson")
    graph = graph_from_alps_xml(name="square lattice", parms={"L": 3, "a": 1})
    with pytest.raises(NotImplementedError, match="three periodic"):
        SystemDescriptor(graph, model).global_operator("Hamiltonian")


@pytest.mark.parametrize(
    "attrs,expr,message",
    [
        ('kernel="yukawa"', "1/r*Sz(i)*Sz(j)", "kernel"),
        ("", "1/r*Sz(i)*Sz(j)", "kernel"),
        ('kernel="coulomb" rmax="1"', "1/r*Sz(i)*Sz(j)", "rmax"),
        ('kernel="coulomb"', "1/r**2*Sz(i)*Sz(j)", "form"),
        ('kernel="dipolar"', "1/r**3*Sz(i)*Sz(j)", "form"),
        ('kernel="dipolar" surface="x"', "1/r**3*Sz(i)*Sz(j)", "surface"),
    ],
)
def test_ewald_errors(tmp_path, attrs, expr, message):
    model = _library(tmp_path, f'<PAIRTERM periodic="ewald" {attrs}>{expr}</PAIRTERM>')
    graph = graph_from_alps_xml(**CUBE)
    with pytest.raises(ValueError, match=message):
        SystemDescriptor(graph, model).global_operator("Hamiltonian")


def test_kernel_without_ewald(tmp_path):
    model = _library(tmp_path, '<PAIRTERM kernel="coulomb">Sz(i)*Sz(j)/r</PAIRTERM>')
    graph = graph_from_alps_xml(**CUBE)
    with pytest.raises(ValueError, match="ewald"):
        SystemDescriptor(graph, model).global_operator("Hamiltonian")
