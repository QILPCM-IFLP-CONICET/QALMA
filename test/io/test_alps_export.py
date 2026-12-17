"""Export of systems to the input files of ALPS 2.x."""

import json
import os
import warnings
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from qalma.alpsmodels import list_models_in_alps_xml
from qalma.geometry import graph_from_alps_xml, list_geometries_in_alps_xml
from qalma.io.alps import (
    ALPS_HAMILTONIANS,
    ALPS_LATTICES,
    AlpsExportError,
    alps_parameters,
    check_alps_graph_representable,
    check_alps_representable,
    export_alps_geometry,
    export_alps_job,
    export_alps_lattice_library,
    export_alps_model_library,
    graph_to_alps_xml,
    write_alps_job,
    write_alps_lattice_library,
    write_alps_parameter_file,
)
from qalma.model import build_system, build_system_from_dims
from qalma.settings import LATTICE_LIB_FILE, MODEL_LIB_FILE

DATA = os.path.join(os.path.dirname(__file__), "..", "data")


def build(graph, model="spin", **parms):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build_system(graph, model, **parms)


def spectrum(system):
    """Sorted eigenvalues of the Hamiltonian of the system."""
    matrix = system.global_operator("Hamiltonian").to_qutip().full()
    return np.sort(np.linalg.eigvalsh(matrix))


def read_task(path):
    """Parameters of a ``<SIMULATION>`` file, as written."""
    root = ET.parse(path).getroot()
    assert root.tag == "SIMULATION"
    return {p.get("name"): p.text for p in root.find("PARAMETERS")}


# ---------------------------------------------------------------------------
# Comparison with ALPS 2.3.0
# ---------------------------------------------------------------------------


def test_spectrum_matches_alps_fulldiag():
    """The spectrum of the Heisenberg ring is the one of ``fulldiag``.

    The reference was computed with ALPS 2.3.0 from the parameters
    ``LATTICE="chain lattice"``, ``MODEL="spin"``, ``L=6`` and ``J=1``.
    """
    with open(os.path.join(DATA, "alps_fulldiag_chain6.json"), encoding="utf-8") as fp:
        reference = json.load(fp)
    system = build("chain lattice", "spin", L=6, J=1)
    exported = alps_parameters(system)
    for key, value in reference["parameters"].items():
        if key in exported:
            assert str(exported[key]) == str(value), key
    assert exported["LATTICE"] == "chain lattice"
    assert exported["MODEL"] == "spin"
    assert np.allclose(spectrum(system), reference["energies"], atol=1e-10)


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------


def test_parameters_of_a_chain():
    system = build("chain lattice", "spin", L=6, J=1)
    assert alps_parameters(system) == {
        "LATTICE": "chain lattice",
        "MODEL": "spin",
        "J": 1,
        "L": 6,
        "a": 1,
    }


def test_defaults_of_the_model_are_not_exported():
    system = build("chain lattice", "spin", L=4, J=1, h=0.5, Jz=2.0)
    parameters = alps_parameters(system)
    assert parameters["h"] == 0.5
    assert parameters["Jz"] == 2.0
    assert "J0" not in parameters
    assert "Gamma" not in parameters


def test_primes_are_restored():
    system = build("nnn chain lattice", "spin", L=6, J=1, J_prima=0.5)
    parameters = alps_parameters(system)
    assert parameters["J'"] == 0.5
    assert not any("_prima" in key for key in parameters)


def test_zero_alpha_is_not_exported():
    system = build("chain lattice", "spin", L=4, Alpha=0)
    assert not any(key.startswith("Alpha") for key in alps_parameters(system))


@pytest.mark.parametrize(
    "model", ["chiral spin", "dipolar spin", "spin loop", "yukawa boson Hubbard"]
)
def test_models_that_alps_does_not_define(model):
    with pytest.raises(AlpsExportError, match="not defined in the model library"):
        alps_parameters(build("chain lattice", model, L=4, Nmax=2))


def test_nonzero_alpha():
    system = build("chain lattice", "spin", L=4, Alpha=0.3)
    with pytest.raises(AlpsExportError, match="Alpha"):
        check_alps_representable(system)


def test_system_from_dimensions():
    with pytest.raises(AlpsExportError):
        alps_parameters(build_system_from_dims({"a": 2, "b": 2}))


def test_alps_models_exist_in_the_library():
    """The names of the constants are in the library of QALMA."""
    root = ET.parse(MODEL_LIB_FILE).getroot()
    names = {h.get("name") for h in root.findall("./HAMILTONIAN")}
    assert ALPS_HAMILTONIANS <= names
    root = ET.parse(LATTICE_LIB_FILE).getroot()
    names = {e.get("name") for e in root if e.tag in ("LATTICEGRAPH", "GRAPH")}
    assert ALPS_LATTICES <= names


# ---------------------------------------------------------------------------
# Graphs
# ---------------------------------------------------------------------------


GRAPHS = [
    ("open chain lattice", {"L": 5}),
    ("chain lattice", {"L": 6}),
    ("nnn chain lattice", {"L": 6}),
    ("square lattice", {"L": 3, "W": 2}),
    ("triangular lattice", {"L": 2, "W": 3}),
    ("open ladder", {"L": 3}),
    ("dimer", {}),
]


@pytest.mark.parametrize("name,geometry", GRAPHS)
def test_explicit_graph_round_trip(tmp_path, name, geometry):
    """A graph written as ``<GRAPH>`` and read back gives the same system."""
    parms = {"J": 1, "J1": 0.5, **geometry}
    original = build(name, "spin", **parms)
    graph = original.spec["graph"]
    path = write_alps_lattice_library(tmp_path / "lattices.xml", graph)
    read = graph_from_alps_xml(path, name, {})
    assert len(read.nodes) == len(graph.nodes)
    assert {t: len(e) for t, e in read.edges.items()} == {
        t: len(e) for t, e in graph.edges.items()
    }
    assert sorted(a["type"] for a in read.nodes.values()) == sorted(
        a["type"] for a in graph.nodes.values()
    )
    assert np.allclose(spectrum(build(read, "spin", **parms)), spectrum(original))


def test_graph_element():
    graph = build("open chain lattice", "spin", L=3).spec["graph"]
    element = graph_to_alps_xml(graph, name="three")
    assert element.tag == "GRAPH"
    assert element.get("name") == "three"
    assert element.get("vertices") == "3"
    assert [v.get("id") for v in element.findall("VERTEX")] == ["1", "2", "3"]
    edges = [
        (e.get("type"), e.get("source"), e.get("target"))
        for e in element.findall("EDGE")
    ]
    assert edges == [("0", "1", "2"), ("0", "2", "3")]
    # coordinates that were declared are written as decimals
    assert element.find("VERTEX/COORDINATE").text == "0.0"


def test_graph_with_loops_is_not_exported():
    graph = build("square lattice with loop", "spin", L=2).spec["graph"]
    assert graph.loops
    with pytest.raises(AlpsExportError, match="loops"):
        graph_to_alps_xml(graph)


def test_duplicated_names_in_a_library(tmp_path):
    graph = build("open chain lattice", "spin", L=3).spec["graph"]
    with pytest.raises(AlpsExportError, match="two graphs"):
        write_alps_lattice_library(tmp_path / "lat.xml", [graph, graph])


# ---------------------------------------------------------------------------
# Job files
# ---------------------------------------------------------------------------


def test_job_files(tmp_path):
    system = build("chain lattice", "spin", L=6, J=1)
    job = export_alps_job(
        system, tmp_path, "parms", parameters={"temperature": 10, "Steps": 100}, seed=7
    )
    assert job.lattice_library is None
    assert sorted(os.listdir(tmp_path)) == ["parms.in.xml", "parms.task1.in.xml"]
    root = ET.parse(job.job_file).getroot()
    assert root.tag == "JOB"
    assert root.find("OUTPUT").get("file") == "parms.out.xml"
    (task,) = root.findall("TASK")
    assert task.get("status") == "new"
    assert task.find("INPUT").get("file") == "parms.task1.in.xml"
    assert task.find("OUTPUT").get("file") == "parms.task1.out.xml"
    assert read_task(job.task_files[0]) == {
        "LATTICE": "chain lattice",
        "MODEL": "spin",
        "J": "1",
        "L": "6",
        "a": "1",
        "SEED": "7",
        "temperature": "10",
        "Steps": "100",
    }
    assert job.parameters[0] == read_task(job.task_files[0])


def test_job_with_several_tasks(tmp_path):
    system = build("chain lattice", "spin", L=4)
    job = export_alps_job(
        system,
        tmp_path,
        "scan",
        parameters=[{"temperature": 1.0}, {"temperature": 0.5}],
        seed=10,
    )
    assert len(job.task_files) == 2
    tasks = [read_task(path) for path in job.task_files]
    assert [t["temperature"] for t in tasks] == ["1.0", "0.5"]
    assert [t["SEED"] for t in tasks] == ["10", "11"]
    root = ET.parse(job.job_file).getroot()
    assert [t.find("INPUT").get("file") for t in root.findall("TASK")] == [
        "scan.task1.in.xml",
        "scan.task2.in.xml",
    ]


def test_no_seed_by_default(tmp_path):
    job = export_alps_job(build("chain lattice", "spin", L=4), tmp_path, "x")
    assert "SEED" not in read_task(job.task_files[0])


def test_library_graph_and_explicit_graph(tmp_path):
    system = build("chain lattice", "spin", L=4)
    by_name = export_alps_job(system, tmp_path, "a", graph="library")
    assert by_name.lattice_library is None
    explicit = export_alps_job(system, tmp_path, "b", graph="explicit")
    assert explicit.lattice_library == str(tmp_path / "b.lattices.xml")
    assert read_task(explicit.task_files[0])["LATTICE_LIBRARY"] == "b.lattices.xml"
    assert read_task(explicit.task_files[0])["LATTICE"] == "chain lattice"


def test_ladder_is_written_explicitly(tmp_path):
    """QALMA's ``ladder`` has more edges than the one of ALPS 2.3.0."""
    system = build("ladder", "spin", L=3, J=1)
    with pytest.raises(AlpsExportError, match="explicit"):
        export_alps_job(system, tmp_path, "l", graph="library")
    job = export_alps_job(system, tmp_path, "l")
    assert job.lattice_library is not None
    read = graph_from_alps_xml(job.lattice_library, "ladder", {})
    assert np.allclose(spectrum(build(read, "spin", J=1)), spectrum(system))


def test_invalid_names(tmp_path):
    system = build("chain lattice", "spin", L=4)
    with pytest.raises(AlpsExportError, match="name of a job"):
        export_alps_job(system, tmp_path, "../escape")
    with pytest.raises(AlpsExportError, match="name of a parameter"):
        write_alps_job(tmp_path, "x", {"a<b": 1})
    with pytest.raises(AlpsExportError, match="number or a string"):
        write_alps_job(tmp_path, "x", {"a": [1, 2]})
    with pytest.raises(AlpsExportError, match="finite"):
        write_alps_job(tmp_path, "x", {"a": float("nan")})
    with pytest.raises(AlpsExportError, match="at least one task"):
        write_alps_job(tmp_path, "x", [])
    with pytest.raises(ValueError, match="graph must be"):
        export_alps_job(system, tmp_path, "x", graph="other")


def test_values_are_escaped(tmp_path):
    job = write_alps_job(tmp_path, "x", {"label": "a<b&c", "flag": True, "S": "1/2"})
    assert read_task(job.task_files[0]) == {"label": "a<b&c", "flag": "1", "S": "1/2"}


def test_parameter_file(tmp_path):
    path = write_alps_parameter_file(
        tmp_path / "parms",
        {"LATTICE": "chain lattice", "local_S": "1/2", "L": 6, "J": 1.5, "J'": 0.5},
    )
    assert open(path, encoding="utf-8").read().splitlines() == [
        'LATTICE="chain lattice"',
        "local_S=1/2",
        "L=6",
        "J=1.5",
        "J'=0.5",
    ]


# ---------------------------------------------------------------------------
# Geometry on its own
# ---------------------------------------------------------------------------


def same_structure(read, graph):
    """Same vertices (by type) and edges (by type), up to the names."""
    return (
        len(read.nodes) == len(graph.nodes)
        and {t: len(e) for t, e in read.edges.items()}
        == {t: len(e) for t, e in graph.edges.items()}
        and sorted(a["type"] for a in read.nodes.values())
        == sorted(a["type"] for a in graph.nodes.values())
    )


def test_graph_check_accepts_ordinary_graphs():
    check_alps_graph_representable(build("chain lattice", L=4).spec["graph"])
    check_alps_graph_representable(build("square lattice", L=3, W=2).spec["graph"])


def test_graph_check_rejects_loops():
    graph = build("single triangle", "chiral spin").spec["graph"]
    assert graph.loops
    with pytest.raises(AlpsExportError, match="loops"):
        check_alps_graph_representable(graph)


def test_graph_check_rejects_site_parameters():
    graph = build("chain lattice", L=3).spec["graph"]
    first = next(iter(graph.nodes))
    graph.nodes[first]["charge"] = "1"
    with pytest.raises(AlpsExportError, match="charge"):
        check_alps_graph_representable(graph)
    with pytest.raises(AlpsExportError, match="charge"):
        graph_to_alps_xml(graph)


def test_geometry_of_a_system_with_a_model_alps_does_not_have(tmp_path):
    system = build("chain lattice", "dipolar spin", L=5)
    with pytest.raises(AlpsExportError):
        export_alps_job(system, tmp_path / "job")
    path = export_alps_geometry(system, tmp_path / "geometry", "dipolar")
    assert path == os.path.join(str(tmp_path / "geometry"), "dipolar.lattices.xml")
    graph = system.spec["graph"]
    assert same_structure(graph_from_alps_xml(path, graph.name, {}), graph)


def test_geometry_of_a_graph(tmp_path):
    graph = build("square lattice", L=3, W=3).spec["graph"]
    path = export_alps_geometry(graph, tmp_path)
    assert os.path.basename(path) == "qalma.lattices.xml"
    assert same_structure(graph_from_alps_xml(path, graph.name, {}), graph)


def test_geometry_errors(tmp_path):
    graph = build("single triangle", "chiral spin").spec["graph"]
    with pytest.raises(AlpsExportError, match="loops"):
        export_alps_geometry(graph, tmp_path)
    ordinary = build("chain lattice", L=3).spec["graph"]
    with pytest.raises(AlpsExportError):
        export_alps_geometry(ordinary, tmp_path, "bad/name")
    with pytest.raises(TypeError):
        export_alps_geometry("chain lattice", tmp_path)


def test_library_of_systems(tmp_path):
    first = build("chain lattice", L=3).spec["graph"]
    second = build("chain lattice", L=4)
    second.spec["graph"].name = "other chain"
    path = write_alps_lattice_library(tmp_path / "two.xml", [first, second])
    assert set(list_geometries_in_alps_xml(path)) == {first.name, "other chain"}


# Parameters of the lattices of the library (each one reads some of them).
LATTICE_PARMS = {"L": 4, "W": 3, "H": 2}


def test_lattice_library_has_the_lattices_without_loops(tmp_path):
    report = export_alps_lattice_library(tmp_path / "qalma.lattices.xml")
    everything = set(list_geometries_in_alps_xml(LATTICE_LIB_FILE))
    assert set(report.exported) | set(report.skipped) == everything
    assert not set(report.exported) & set(report.skipped)
    assert set(report.skipped) == {
        "square lattice with loop",
        "triangular strip periodic",
        "triangular strip open",
        "single triangle",
    }
    assert set(report.skipped.values()) == {"it has loops"}
    assert set(list_geometries_in_alps_xml(report.path)) == set(report.exported)


def test_lattice_library_has_the_same_graphs(tmp_path):
    report = export_alps_lattice_library(tmp_path / "qalma.lattices.xml")
    assert len(report.exported) > 30
    for name in report.exported:
        reference = graph_from_alps_xml(LATTICE_LIB_FILE, name, LATTICE_PARMS)
        copy = graph_from_alps_xml(report.path, name, LATTICE_PARMS)
        assert copy == reference, name


def test_lattice_library_of_some_names(tmp_path):
    path = tmp_path / "some.xml"
    report = export_alps_lattice_library(path, ["chain lattice", "ladder"])
    assert report.exported == ("chain lattice", "ladder")
    assert report.skipped == {}
    root = ET.parse(path).getroot()
    assert {e.get("name") for e in root.findall("LATTICEGRAPH")} == {
        "chain lattice",
        "ladder",
    }
    # Only the definitions that the lattices need are copied.
    assert len(root.findall("UNITCELL")) <= 2
    assert len(root.findall("LATTICE")) <= 2
    graph = graph_from_alps_xml(str(path), "ladder", LATTICE_PARMS)
    assert graph == graph_from_alps_xml(LATTICE_LIB_FILE, "ladder", LATTICE_PARMS)


def test_lattice_library_of_names_that_cannot_be_exported(tmp_path):
    path = tmp_path / "bad.xml"
    with pytest.raises(AlpsExportError, match="loops"):
        export_alps_lattice_library(path, ["chain lattice", "single triangle"])
    with pytest.raises(AlpsExportError, match="no geometry"):
        export_alps_lattice_library(path, ["no such lattice"])


def test_lattice_library_from_another_file(tmp_path):
    source = tmp_path / "source.xml"
    write_alps_lattice_library(source, build("chain lattice", L=3).spec["graph"])
    report = export_alps_lattice_library(
        tmp_path / "copy.xml", lattice_lib_file=str(source)
    )
    assert report.exported == ("chain lattice",)
    assert report.skipped == {}


# ---------------------------------------------------------------------------
# Model library
# ---------------------------------------------------------------------------

MODEL_PARMS = {
    "spin": {"J": 1, "h": 0.3, "Alpha": 0.5, "J1": 0.4, "K": 0.2},
    "hardcore boson": {"t": 1, "V": 0.5, "mu": 0.2},
    "boson Hubbard": {"t": 1, "U": 2, "Nmax": 2},
    "fermion Hubbard": {"t": 1, "U": 2, "mu": 0.3},
    "alternative fermion Hubbard": {"t": 1, "U": 2},
    "spinless fermions": {"t": 1, "V": 0.5},
    "t-J": {"t": 1, "J": 0.5},
    "alternative t-J": {"t": 1, "J": 0.5},
}


def hamiltonians(path):
    root = ET.parse(path).getroot()
    return {e.get("name") for e in root.findall("HAMILTONIAN")}


def test_model_library_has_the_models_without_long_range_or_loops(tmp_path):
    report = export_alps_model_library(tmp_path / "qalma.models.xml")
    everything = hamiltonians(MODEL_LIB_FILE)
    assert set(report.exported) | set(report.skipped) == everything
    assert not set(report.exported) & set(report.skipped)
    assert set(report.skipped) == {
        "dipolar spin",
        "coulomb boson Hubbard",
        "yukawa boson Hubbard",
        "spin loop",
        "chiral spin",
    }
    assert set(report.exported) == ALPS_HAMILTONIANS
    assert hamiltonians(report.path) == set(report.exported)
    assert set(report.exported) <= set(list_models_in_alps_xml(report.path))


@pytest.mark.parametrize("model", sorted(MODEL_PARMS))
def test_model_library_gives_the_same_hamiltonian(tmp_path, model):
    path = export_alps_model_library(tmp_path / "models.xml").path
    parms = MODEL_PARMS[model]
    reference = build("open chain lattice", model, L=3, **parms)
    copy = build("open chain lattice", model, models_lib_file=path, L=3, **parms)
    assert np.allclose(spectrum(copy), spectrum(reference))


def test_model_library_of_some_names(tmp_path):
    path = tmp_path / "some.xml"
    report = export_alps_model_library(path, ["spin"])
    assert report.exported == ("spin",)
    root = ET.parse(path).getroot()
    assert [e.get("name") for e in root.findall("HAMILTONIAN")] == ["spin"]
    # Only what the model needs: the bases and the operators it calls.
    assert [e.get("name") for e in root.findall("BASIS")] == ["spin"]
    assert [e.get("name") for e in root.findall("SITEBASIS")] == ["spin"]
    operators = {e.get("name") for e in root.findall("BONDOPERATOR")}
    assert {"exchange_xy", "exchange_x", "biquadratic"} <= operators
    assert "fermion_hop" not in operators


def test_model_library_of_names_that_cannot_be_exported(tmp_path):
    path = tmp_path / "bad.xml"
    with pytest.raises(AlpsExportError, match="long-range"):
        export_alps_model_library(path, ["spin", "dipolar spin"])
    with pytest.raises(AlpsExportError, match="loop"):
        export_alps_model_library(path, ["chiral spin"])
    with pytest.raises(AlpsExportError, match="no Hamiltonian"):
        export_alps_model_library(path, ["no such model"])


def test_library_files_have_no_declaration(tmp_path):
    """The parser of ALPS reads a file with only a declaration as empty."""
    graph = build("chain lattice", L=3).spec["graph"]
    paths = {
        write_alps_lattice_library(tmp_path / "graph.xml", graph): "LATTICES",
        export_alps_lattice_library(tmp_path / "lattices.xml").path: "LATTICES",
        export_alps_model_library(tmp_path / "models.xml").path: "MODELS",
    }
    for path, root in paths.items():
        with open(path, encoding="utf-8") as stream:
            text = stream.read()
        assert text.startswith(f"<{root}>")
        assert "<?" not in text
        assert ET.parse(path).getroot().tag == root
