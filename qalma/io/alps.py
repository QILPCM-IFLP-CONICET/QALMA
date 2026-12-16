r"""Export of systems to the input files of ALPS 2.x.

ALPS 2.x (the legacy applications ``fulldiag``, ``sparsediag``, ``loop``,
``dirloop_sse``, ``worm``, ``dmrg``, ...) reads its jobs from XML files and
its models and lattices from XML libraries, the same format that QALMA reads
(see :func:`qalma.model.build_system`). This module writes the other
direction: given a :class:`~qalma.model.SystemDescriptor` it writes the job
files of ALPS, and, when the lattice cannot be referred to by name, a lattice
library with the graph written out explicitly.

.. code-block:: python

    from qalma import build_system
    from qalma.io.alps import export_alps_job

    system = build_system("chain lattice", "spin", L=8, J=1)
    job = export_alps_job(
        system, "run", "heisenberg", parameters={"temperature": 0.5}, seed=1
    )
    # cd run; dirloop_sse --write-xml heisenberg.in.xml

The export is a *partial* map. ALPS 2.x only has site and bond terms of up to
two bodies on the edges of a graph, and QALMA defines more than that. An
object that ALPS cannot represent raises :class:`AlpsExportError`; nothing
is truncated silently. In particular, the following are not exported:

* models that are not defined in the model library of ALPS 2.3.0: the long
  range ones (``dipolar spin``, ``coulomb boson Hubbard``,
  ``yukawa boson Hubbard``, which use ``<PAIRTERM>``), the ones with terms of
  three or more bodies (``chiral spin``, ``spin loop``, which use loop terms),
  and the ones defined from the dimensions of the sites;
* the ``spin`` model with a nonzero ``Alpha`` (an extension of QALMA).

The names of the parameters follow ALPS: the primes that QALMA replaces by
``_prima`` internally are restored (``J_prima`` is written as ``J'``).

The geometry can be exported on its own, even when the model cannot: a graph
without loops and without the site parameters that the long-range terms use
is an ordinary ALPS graph (:func:`export_alps_geometry`), and so are the
lattices of the library of QALMA that have no loops
(:func:`export_alps_lattice_library`). The models of the library of QALMA that
have no long-range or loop terms can be written as a model library for ALPS
too (:func:`export_alps_model_library`). The terms of the model that ALPS does
not have (``<PAIRTERM>``, loop terms) are not part of the geometry, and they
are not exported.

.. note::

    The parameters of the models are exported, not their definitions. The
    names of the models and of the lattices of the library of ALPS 2.3.0 that
    have the same definition in QALMA are listed in
    :data:`ALPS_HAMILTONIANS` and :data:`ALPS_LATTICES`.
"""

from __future__ import annotations

import copy
import math
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
from xml.sax.saxutils import escape, quoteattr

import numpy as np

from qalma.alpsmodels import model_from_alps_xml
from qalma.geometry import GraphDescriptor, graph_from_alps_xml
from qalma.model import SystemDescriptor
from qalma.settings import LATTICE_LIB_FILE, MODEL_LIB_FILE
from qalma.utils import eval_expr

__all__ = [
    "ALPS_HAMILTONIANS",
    "ALPS_LATTICES",
    "AlpsExportError",
    "AlpsJob",
    "AlpsLatticeLibrary",
    "AlpsModelLibrary",
    "alps_parameters",
    "check_alps_graph_representable",
    "check_alps_representable",
    "export_alps_geometry",
    "export_alps_job",
    "export_alps_lattice_library",
    "export_alps_model_library",
    "graph_to_alps_xml",
    "write_alps_job",
    "write_alps_lattice_library",
    "write_alps_parameter_file",
]


class AlpsExportError(ValueError):
    """The object cannot be written in the format of ALPS 2.x."""


#: Hamiltonians of the model library of ALPS 2.3.0 whose definition is
#: identical in QALMA (the ``spin`` Hamiltonian of QALMA adds the parameter
#: ``Alpha``, and is identical to the one of ALPS if it is zero).
ALPS_HAMILTONIANS = frozenset(
    {
        "spin",
        "boson Hubbard",
        "hardcore boson",
        "fermion Hubbard",
        "alternative fermion Hubbard",
        "Ian's fermion Hubbard",
        "spinless fermions",
        "Kondo lattice",
        "t-J",
        "alternative t-J",
    }
)

#: Graphs and lattice graphs of the lattice library of ALPS 2.3.0 that are
#: identical in QALMA, together with the lattice and the unit cell they use.
#: The other ones that exist in both libraries (for example ``ladder``, which
#: uses a unit cell with more edges in QALMA) are exported explicitly.
ALPS_LATTICES = frozenset(
    {
        "4-site mixed",
        "5-site dimerized",
        "Kagome lattice",
        "anisotropic simple cubic lattice",
        "anisotropic triangular lattice",
        "chain lattice",
        "depleted square lattice",
        "dimer",
        "frustrated square lattice",
        "inhomogeneous anisotropic simple cubic lattice",
        "inhomogeneous chain lattice",
        "inhomogeneous simple cubic lattice",
        "inhomogeneous square lattice",
        "nnn chain lattice",
        "nnn open chain lattice",
        "open chain lattice",
        "open simple cubic lattice",
        "open square lattice",
        "simple cubic lattice",
        "site",
        "square lattice",
        "square lattice 3x3",
        "square lattice 4x4",
        "triangle",
        "triangular lattice",
    }
)

_XML_DECLARATION = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<?xml-stylesheet type="text/xsl" href="ALPS.xsl"?>\n'
)
_XSI = 'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"'
_JOB_SCHEMA = "http://xml.comp-phys.org/2003/8/job.xsd"
_SIMULATION_SCHEMA = "http://xml.comp-phys.org/2002/10/QMCXML.xsd"

_FILE_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")
_PARAMETER_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_.' -]*$")
_NUMBER = re.compile(r"^[+-]?\d+(\.\d*)?([eE][+-]?\d+)?(/\d+)?$")
_ALPHA_NAME = re.compile(r"^Alpha(\d*|_prima)$")


# ---------------------------------------------------------------------------
# Checks and parameters
# ---------------------------------------------------------------------------


def check_alps_representable(system: SystemDescriptor) -> None:
    """Raise :class:`AlpsExportError` if ALPS 2.x cannot represent ``system``.

    The model must be one of :data:`ALPS_HAMILTONIANS`, with no pair terms
    (long range interactions) and no loop terms (terms of three or more
    bodies), and, for the ``spin`` model, with ``Alpha`` equal to zero.
    """
    model = system.spec["model"]
    if model.name not in ALPS_HAMILTONIANS:
        raise AlpsExportError(
            f"The model {model.name!r} is not defined in the model library "
            "of ALPS 2.3.0, so it cannot be exported. Models that ALPS "
            f"defines: {', '.join(sorted(ALPS_HAMILTONIANS))}."
        )
    hamiltonian = model.global_ops.get("Hamiltonian", {})
    if hamiltonian.get("pair terms"):
        raise AlpsExportError(
            f"The model {model.name!r} has long range terms (<PAIRTERM>), "
            "which ALPS 2.x does not have."
        )
    if hamiltonian.get("loop terms"):
        raise AlpsExportError(
            f"The model {model.name!r} has loop terms (three or more bodies), "
            "which ALPS 2.x does not have."
        )
    if model.name == "spin":
        parms = dict(system.spec["parms"])
        for key in parms:
            if not _ALPHA_NAME.match(key):
                continue
            value = eval_expr(parms[key], parms)
            if isinstance(value, (int, float, np.number)) and value == 0:
                continue
            raise AlpsExportError(
                f"The parameter {key!r} of the model 'spin' must be zero, "
                f"but it evaluates to {value!r}. It is an extension of QALMA "
                "that ALPS 2.x does not have."
            )


def _to_alps_name(name: str) -> str:
    """Restore the primes that QALMA writes as ``_prima``."""
    return name.replace("_prima", "'")


def _scalar_text(value: Any) -> str:
    """Return the text of a parameter value, or raise AlpsExportError."""
    if isinstance(value, (bool, np.bool_)):
        return "1" if value else "0"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            raise AlpsExportError(f"The parameter value {value!r} is not finite.")
        return repr(float(value))
    if isinstance(value, str):
        return _to_alps_name(value)
    raise AlpsExportError(
        f"A parameter value must be a number or a string. Got {type(value).__name__}."
    )


def alps_parameters(
    system: SystemDescriptor, *, models_lib_file: str = MODEL_LIB_FILE
) -> Dict[str, Any]:
    """Return the parameters of ``system`` as ALPS 2.x expects them.

    The result has ``MODEL`` and ``LATTICE`` (the name of the graph), and the
    parameters whose value is not the default of the model in
    ``models_lib_file``. The names have the primes restored.

    Raises
    ------
    AlpsExportError
        If the system cannot be represented in ALPS 2.x (see
        :func:`check_alps_representable`).
    """
    check_alps_representable(system)
    model = system.spec["model"]
    defaults = model_from_alps_xml(models_lib_file, model.name, {}).parms
    result: Dict[str, Any] = {
        "LATTICE": system.spec["graph"].name,
        "MODEL": model.name,
    }
    for key, value in system.spec["parms"].items():
        if key in defaults and defaults[key] == value:
            continue
        if model.name == "spin" and _ALPHA_NAME.match(key):
            continue  # zero (checked above), and unknown to ALPS
        result[_to_alps_name(key)] = value
    return result


# ---------------------------------------------------------------------------
# Graphs and lattice libraries
# ---------------------------------------------------------------------------


def _type_text(kind: Any, what: str) -> str:
    """Return the type of a vertex or an edge, which ALPS requires as an integer."""
    text = str(kind)
    if not text.isdigit():
        raise AlpsExportError(
            f"The {what} type {kind!r} is not a non-negative integer."
        )
    return text


#: Attributes of the sites of a graph that are geometry. The others are the
#: site parameters that the long-range terms of the model read.
_GEOMETRY_KEYS = frozenset({"type", "coords", "generated_coords"})


def check_alps_graph_representable(graph: GraphDescriptor) -> None:
    """Check that ``graph`` is an ordinary graph of ALPS 2.x.

    The graph of ALPS 2.x are vertices (with a type and, optionally, a
    position) and typed edges. A graph that has loops (sets of sites for the
    loop terms of the model), or sites with parameters (which the long-range
    terms of the model read) cannot be written.

    Raises
    ------
    AlpsExportError
        If the graph is not representable.
    """
    if graph.loops:
        raise AlpsExportError(
            f"The graph {graph.name!r} has loops, which ALPS 2.x does not have."
        )
    extra = sorted(
        {key for attrs in graph.nodes.values() for key in attrs} - _GEOMETRY_KEYS
    )
    if extra:
        raise AlpsExportError(
            f"The sites of the graph {graph.name!r} have the parameters {extra}, "
            "which are for long-range terms that ALPS 2.x does not have."
        )


def graph_to_alps_xml(graph: GraphDescriptor, name: Optional[str] = None) -> ET.Element:
    """Return the ``<GRAPH>`` element that describes ``graph``.

    Vertices are numbered from 1 in the order of the nodes of the graph. The
    coordinates are written only if they were declared (the ones generated
    for the layout are not). The unit cell, the lattice and the loops are not
    written: the result is a finite graph, without translation symmetry.

    Raises
    ------
    AlpsExportError
        If the graph is not representable (see
        :func:`check_alps_graph_representable`), or has a type that is not an
        integer.
    """
    check_alps_graph_representable(graph)
    names = list(graph.nodes)
    ident = {node: pos for pos, node in enumerate(names, 1)}
    root = ET.Element("GRAPH", name=name or graph.name, vertices=str(len(names)))
    for node in names:
        attrs = graph.nodes[node]
        vertex = ET.SubElement(
            root,
            "VERTEX",
            id=str(ident[node]),
            type=_type_text(attrs.get("type", "0"), "vertex"),
        )
        coords = attrs.get("coords")
        if coords is not None and not attrs.get("generated_coords", False):
            ET.SubElement(vertex, "COORDINATE").text = " ".join(
                repr(float(c)) for c in coords
            )
    for edge_type, edges in graph.edges.items():
        kind = _type_text(edge_type, "edge")
        for edge in edges:
            ET.SubElement(
                root,
                "EDGE",
                type=kind,
                source=str(ident[edge[0]]),
                target=str(ident[edge[1]]),
            )
    return root


def _write_xml(path: Union[str, os.PathLike], root: ET.Element) -> None:
    """Write ``root`` as a library file that ALPS 2.x can read.

    The library files of ALPS have no XML declaration, and this is on purpose:
    its parser (``parse_tag`` in ``alps/xml/src/parser/parser.C``) only takes
    double quotes in the declaration (ElementTree writes single quotes) and,
    after the declaration, it skips everything up to the next ``?>``, so a
    file with a declaration and no second processing instruction (the job
    files have ``<?xml-stylesheet ...?>``) is read as empty.
    """
    ET.indent(root)
    text = ET.tostring(root, encoding="unicode") + "\n"
    with open(path, "wb") as stream:
        stream.write(text.encode("ascii", "xmlcharrefreplace"))


def _as_graph(source: Union[GraphDescriptor, SystemDescriptor]) -> GraphDescriptor:
    """Return the graph of ``source``, which is a graph or a system."""
    if isinstance(source, GraphDescriptor):
        return source
    if isinstance(source, SystemDescriptor):
        return source.spec["graph"]  # type: ignore[no-any-return]
    raise TypeError(
        f"Expected a GraphDescriptor or a SystemDescriptor. Got {type(source)!r}."
    )


def write_alps_lattice_library(
    path: Union[str, os.PathLike],
    graphs: Union[
        GraphDescriptor,
        SystemDescriptor,
        Sequence[Union[GraphDescriptor, SystemDescriptor]],
    ],
) -> str:
    """Write a lattice library with ``graphs`` and return its path.

    The library is a ``<LATTICES>`` file with one ``<GRAPH>`` per graph (see
    :func:`graph_to_alps_xml`), named as the graph. A system stands for its
    graph. It can be read by :func:`qalma.geometry.graph_from_alps_xml` and
    by ALPS 2.x, which takes its path from the parameter
    ``LATTICE_LIBRARY``.
    """
    if isinstance(graphs, (GraphDescriptor, SystemDescriptor)):
        graphs = [graphs]
    root = ET.Element("LATTICES")
    names = set()
    for source in graphs:
        graph = _as_graph(source)
        if graph.name in names:
            raise AlpsExportError(f"There are two graphs called {graph.name!r}.")
        names.add(graph.name)
        root.append(graph_to_alps_xml(graph))
    _write_xml(path, root)
    return os.fspath(path)


def export_alps_geometry(
    source: Union[GraphDescriptor, SystemDescriptor],
    directory: Union[str, os.PathLike],
    name: str = "qalma",
) -> str:
    """Write the geometry of ``source`` as the lattice library ``<name>.lattices.xml``.

    Unlike :func:`export_alps_job`, the model is not looked at: the geometry of
    a system whose model ALPS cannot represent (say, a long-range model) can
    be exported if the graph can (see :func:`check_alps_graph_representable`).
    The graph is written out as in :func:`write_alps_lattice_library`.

    Parameters
    ----------
    source : GraphDescriptor or SystemDescriptor
        The graph, or the system that has it.
    directory : str or path
        Directory of the file.
    name : str, default="qalma"
        Prefix of the file.

    Returns
    -------
    str
        The path of the lattice library.

    Raises
    ------
    AlpsExportError
        If the graph is not representable.
    """
    graph = _as_graph(source)
    _check_file_name(name)
    directory = os.fspath(directory)
    os.makedirs(directory, exist_ok=True)
    return write_alps_lattice_library(
        os.path.join(directory, f"{name}.lattices.xml"), graph
    )


@dataclass
class AlpsLatticeLibrary:
    """Result of :func:`export_alps_lattice_library`."""

    #: Path of the lattice library that was written.
    path: str
    #: Names of the geometries that were written.
    exported: Tuple[str, ...] = ()
    #: Names of the geometries that were not, with the reason.
    skipped: Dict[str, str] = field(default_factory=dict)


def _lattice_library_obstacle(
    entry: ET.Element,
    cells: Mapping[str, ET.Element],
    lattices: Mapping[str, ET.Element],
) -> Optional[str]:
    """Return why the library entry cannot be exported, or None."""
    parts = [entry]
    if entry.tag == "LATTICEGRAPH":
        cell_ref = entry.find("./UNITCELL")
        lattice_ref = entry.find("./FINITELATTICE/LATTICE")
        cell = cells.get(cell_ref.get("ref", "")) if cell_ref is not None else None
        lattice = (
            lattices.get(lattice_ref.get("ref", ""))
            if lattice_ref is not None
            else None
        )
        if cell is None or lattice is None:
            return "it refers to a unit cell or a lattice that is not defined"
        parts.extend([cell, lattice])
    for part in parts:
        if part.find(".//LOOP") is not None or part.find(".//NODE") is not None:
            return "it has loops"
        if any(v.find("./PARAMETER") is not None for v in part.iter("VERTEX")):
            return "its sites have parameters (long-range terms)"
    return None


def export_alps_lattice_library(
    path: Union[str, os.PathLike],
    names: Optional[Sequence[str]] = None,
    *,
    lattice_lib_file: str = LATTICE_LIB_FILE,
) -> AlpsLatticeLibrary:
    """Write the lattices of the library of QALMA that ALPS 2.x can read.

    The definitions (``<LATTICEGRAPH>`` and ``<GRAPH>``, with the
    ``<LATTICE>`` and ``<UNITCELL>`` that they refer to) are copied as they
    are, so the lattices stay parametric (``L``, ``W``, ...). The ones with
    loops, or whose sites have parameters for long-range terms, are left out.
    The result can be used as the ``LATTICE_LIBRARY`` of a job, to run ALPS on
    the lattices that QALMA defines and ALPS does not (or defines
    differently, see :data:`ALPS_LATTICES`).

    Parameters
    ----------
    path : str or path
        File to write.
    names : sequence of str, optional
        Names of the geometries to write. By default, all those that can be
        written.
    lattice_lib_file : str
        Library that is copied. By default, the one of QALMA.

    Returns
    -------
    AlpsLatticeLibrary
        The path, the names that were written, and the ones that were left
        out with the reason.

    Raises
    ------
    AlpsExportError
        If ``names`` has a geometry that does not exist or cannot be written.
    """
    root = ET.parse(lattice_lib_file).getroot()
    lattices = {e.get("name", ""): e for e in root.findall("./LATTICE")}
    cells = {e.get("name", ""): e for e in root.findall("./UNITCELL")}
    entries: Dict[str, ET.Element] = {}
    for element in root.findall("./GRAPH") + root.findall("./LATTICEGRAPH"):
        entries.setdefault(element.get("name", ""), element)

    requested = list(entries) if names is None else list(names)
    selected: List[ET.Element] = []
    skipped: Dict[str, str] = {}
    for name in requested:
        entry = entries.get(name)
        reason = (
            f"there is no geometry called {name!r} in {lattice_lib_file}"
            if entry is None
            else _lattice_library_obstacle(entry, cells, lattices)
        )
        if reason is None and entry is not None:
            selected.append(entry)
        elif names is not None:
            raise AlpsExportError(f"Cannot export {name!r}: {reason}.")
        else:
            skipped[name] = reason or ""

    needed_lattices = set()
    needed_cells = set()
    for entry in selected:
        if entry.tag == "LATTICEGRAPH":
            needed_cells.add(entry.find("./UNITCELL").get("ref"))  # type: ignore[union-attr]
            needed_lattices.add(
                entry.find("./FINITELATTICE/LATTICE").get("ref")  # type: ignore[union-attr]
            )

    selected_ids = {id(entry) for entry in selected}
    out = ET.Element("LATTICES")
    for element in root:
        keep = (
            (element.tag == "LATTICE" and element.get("name") in needed_lattices)
            or (element.tag == "UNITCELL" and element.get("name") in needed_cells)
            or id(element) in selected_ids
        )
        if keep:
            out.append(copy.deepcopy(element))
    _write_xml(path, out)
    return AlpsLatticeLibrary(
        path=os.fspath(path),
        exported=tuple(entry.get("name", "") for entry in selected),
        skipped=skipped,
    )


@dataclass
class AlpsModelLibrary:
    """Result of :func:`export_alps_model_library`."""

    #: Path of the model library that was written.
    path: str
    #: Names of the Hamiltonians that were written.
    exported: Tuple[str, ...] = ()
    #: Names of the Hamiltonians that were not, with the reason.
    skipped: Dict[str, str] = field(default_factory=dict)


_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")

#: Tags of the entries of a model library that an expression can name.
_NAMED_OPERATORS = ("SITEOPERATOR", "BONDOPERATOR", "GLOBALOPERATOR")


def _model_library_dependencies(
    entry: ET.Element, root: ET.Element
) -> Tuple[List[ET.Element], Optional[str]]:
    """Return the entries of the library that ``entry`` needs, and an obstacle.

    A Hamiltonian refers to its ``<BASIS>``, which refers to its
    ``<SITEBASIS>`` (attribute ``ref``), and its expressions call the named
    operators of the library (``exchange_xy(i,j)``), which may call others.
    The obstacle is the reason why the Hamiltonian cannot be exported, or
    None.
    """
    by_tag: Dict[str, Dict[str, ET.Element]] = {}
    for element in root:
        by_tag.setdefault(element.tag, {}).setdefault(element.get("name", ""), element)

    found: Dict[int, ET.Element] = {}
    pending = [entry]
    while pending:
        element = pending.pop()
        if id(element) in found:
            continue
        found[id(element)] = element
        if element.tag == "PAIRTERM" or element.find(".//PAIRTERM") is not None:
            return [], "it has long-range terms (<PAIRTERM>)"
        if element.find(".//LOOPTERM") is not None:
            return [], "it has loop terms (<LOOPTERM>)"
        for node in element.iter():
            ref = node.get("ref")
            if ref is not None and node.tag in ("BASIS", "SITEBASIS"):
                target = by_tag.get(node.tag, {}).get(ref)
                if target is None:
                    return [], f"it refers to the undefined <{node.tag}> {ref!r}"
                pending.append(target)
        words = set(_IDENTIFIER.findall("".join(element.itertext())))
        for tag in _NAMED_OPERATORS:
            for name, target in by_tag.get(tag, {}).items():
                if name in words:
                    pending.append(target)
    found.pop(id(entry))
    return list(found.values()), None


def export_alps_model_library(
    path: Union[str, os.PathLike],
    names: Optional[Sequence[str]] = None,
    *,
    models_lib_file: str = MODEL_LIB_FILE,
) -> AlpsModelLibrary:
    """Write the models of the library of QALMA that ALPS 2.x can read.

    The ``<HAMILTONIAN>`` entries are copied as they are, with the
    ``<BASIS>``, ``<SITEBASIS>`` and named operators (``<SITEOPERATOR>``,
    ``<BONDOPERATOR>``, ``<GLOBALOPERATOR>``) that they use. The Hamiltonians
    with long-range terms (``<PAIRTERM>``) or loop terms (``<LOOPTERM>``) are
    left out: ALPS does not have them. The result can be used as the
    ``MODEL_LIBRARY`` of a job, to run ALPS on the models that QALMA extends,
    such as ``spin`` with ``Alpha`` (which uses the operators ``Sy`` and
    ``exchange_x``, and is rejected by :func:`check_alps_representable`
    otherwise), see :data:`ALPS_HAMILTONIANS`.

    Parameters
    ----------
    path : str or path
        File to write.
    names : sequence of str, optional
        Names of the Hamiltonians to write. By default, all those that can be
        written.
    models_lib_file : str
        Library that is copied. By default, the one of QALMA.

    Returns
    -------
    AlpsModelLibrary
        The path, the names that were written, and the ones that were left
        out with the reason.

    Raises
    ------
    AlpsExportError
        If ``names`` has a Hamiltonian that does not exist or cannot be
        written.
    """
    root = ET.parse(models_lib_file).getroot()
    entries: Dict[str, ET.Element] = {}
    for element in root.findall("./HAMILTONIAN"):
        entries.setdefault(element.get("name", ""), element)

    requested = list(entries) if names is None else list(names)
    keep_ids = set()
    exported: List[str] = []
    skipped: Dict[str, str] = {}
    for name in requested:
        entry = entries.get(name)
        if entry is None:
            reason: Optional[str] = (
                f"there is no Hamiltonian called {name!r} in {models_lib_file}"
            )
            needed: List[ET.Element] = []
        else:
            needed, reason = _model_library_dependencies(entry, root)
        if reason is None and entry is not None:
            exported.append(name)
            keep_ids.add(id(entry))
            keep_ids.update(id(element) for element in needed)
        elif names is not None:
            raise AlpsExportError(f"Cannot export {name!r}: {reason}.")
        else:
            skipped[name] = reason or ""

    out = ET.Element("MODELS")
    for element in root:
        if id(element) in keep_ids:
            out.append(copy.deepcopy(element))
    _write_xml(path, out)
    return AlpsModelLibrary(
        path=os.fspath(path), exported=tuple(exported), skipped=skipped
    )


def _library_graph_matches(graph: GraphDescriptor) -> bool:
    """Tell if ALPS 2.3.0 defines a graph that is the same as ``graph``."""
    if graph.name not in ALPS_LATTICES:
        return False
    try:
        reference = graph_from_alps_xml(LATTICE_LIB_FILE, graph.name, graph.parms)
    except (ValueError, KeyError, SyntaxError):
        return False
    return bool(reference == graph)


# ---------------------------------------------------------------------------
# Job files
# ---------------------------------------------------------------------------


@dataclass
class AlpsJob:
    """Files written by :func:`write_alps_job` and :func:`export_alps_job`."""

    #: Directory of the files.
    directory: str
    #: Name of the job (the prefix of the files).
    name: str
    #: Path of the job file, which is the argument of the ALPS applications.
    job_file: str
    #: Paths of the input file of each task.
    task_files: List[str] = field(default_factory=list)
    #: Path of the lattice library, if the graph was written explicitly.
    lattice_library: Optional[str] = None
    #: Parameters of each task, as written in the files.
    parameters: List[Dict[str, str]] = field(default_factory=list)


def _check_file_name(name: str) -> None:
    if not _FILE_NAME.match(name):
        raise AlpsExportError(
            f"{name!r} is not valid as the name of a job (letters, digits, "
            "'_', '.' and '-')."
        )


def _parameter_texts(parameters: Mapping[str, Any]) -> Dict[str, str]:
    """Return the text of each parameter, checking names and values."""
    texts = {}
    for key, value in parameters.items():
        if not _PARAMETER_NAME.match(key):
            raise AlpsExportError(f"{key!r} is not valid as a name of a parameter.")
        texts[key] = _scalar_text(value)
    return texts


def write_alps_job(
    directory: Union[str, os.PathLike],
    name: str,
    tasks: Union[Mapping[str, Any], Sequence[Mapping[str, Any]]],
) -> AlpsJob:
    """Write the job file and the input file of each task.

    The files are the ones that ``parameter2xml`` writes: ``<name>.in.xml``
    (a ``<JOB>`` that refers to the tasks) and ``<name>.task<i>.in.xml`` (a
    ``<SIMULATION>`` with the ``<PARAMETERS>`` of the task, numbered from 1).
    The applications of ALPS 2.x are run on the job file, for example
    ``fulldiag --write-xml name.in.xml``, from ``directory``.

    Parameters
    ----------
    directory : str or path
        Directory of the files. It is created if it does not exist.
    name : str
        Prefix of the files.
    tasks : mapping or sequence of mappings
        Parameters of each task. Values are numbers or strings (bools are
        written as 1 or 0).

    Raises
    ------
    AlpsExportError
        If a name or a value is not valid.
    """
    _check_file_name(name)
    if isinstance(tasks, Mapping):
        tasks = [tasks]
    if not tasks:
        raise AlpsExportError("A job needs at least one task.")
    texts = [_parameter_texts(task) for task in tasks]
    os.makedirs(directory, exist_ok=True)
    directory = os.fspath(directory)

    task_files = []
    job_lines = [
        f'<JOB {_XSI} xsi:noNamespaceSchemaLocation="{_JOB_SCHEMA}">',
        f'  <OUTPUT file="{name}.out.xml"/>',
    ]
    for number, parameters in enumerate(texts, 1):
        task = f"{name}.task{number}"
        job_lines += [
            '  <TASK status="new">',
            f'    <INPUT file="{task}.in.xml"/>',
            f'    <OUTPUT file="{task}.out.xml"/>',
            "  </TASK>",
        ]
        lines = [
            f'<SIMULATION {_XSI} xsi:noNamespaceSchemaLocation="{_SIMULATION_SCHEMA}">',
            "  <PARAMETERS>",
        ]
        lines += [
            f"    <PARAMETER name={quoteattr(key)}>{escape(text)}</PARAMETER>"
            for key, text in parameters.items()
        ]
        lines += ["  </PARAMETERS>", "</SIMULATION>"]
        path = os.path.join(directory, f"{task}.in.xml")
        _write_text(path, _XML_DECLARATION + "\n".join(lines) + "\n")
        task_files.append(path)
    job_lines.append("</JOB>")
    job_file = os.path.join(directory, f"{name}.in.xml")
    _write_text(job_file, _XML_DECLARATION + "\n".join(job_lines) + "\n")
    return AlpsJob(directory, name, job_file, task_files, None, texts)


def _write_text(path: str, text: str) -> None:
    with open(path, "w", encoding="utf-8") as stream:
        stream.write(text)


def write_alps_parameter_file(
    path: Union[str, os.PathLike], parameters: Mapping[str, Any]
) -> str:
    """Write a parameter file for ``parameter2xml`` and return its path.

    Each line is ``NAME=value``. Numbers (and fractions such as ``1/2``) are
    written as they are, and the rest of the strings between double quotes.
    """
    lines = []
    for key, text in _parameter_texts(parameters).items():
        if _NUMBER.match(text):
            lines.append(f"{key}={text}")
        else:
            lines.append(f'{key}="{text.replace(chr(34), chr(92) + chr(34))}"')
    _write_text(os.fspath(path), "\n".join(lines) + "\n")
    return os.fspath(path)


def export_alps_job(
    system: SystemDescriptor,
    directory: Union[str, os.PathLike],
    name: str = "qalma",
    *,
    parameters: Union[None, Mapping[str, Any], Sequence[Mapping[str, Any]]] = None,
    graph: str = "auto",
    seed: Optional[int] = None,
    models_lib_file: str = MODEL_LIB_FILE,
) -> AlpsJob:
    """Write the ALPS 2.x job of ``system``.

    The parameters of the system (see :func:`alps_parameters`) are common to
    all the tasks. The graph is referred to by name if it is the same as the
    one of the library of ALPS 2.3.0, and otherwise it is written to the
    lattice library ``<name>.lattices.xml`` of the job, which the parameter
    ``LATTICE_LIBRARY`` points to (relative to the directory where the
    application runs).

    Parameters
    ----------
    system : SystemDescriptor
        The system to export. It must satisfy
        :func:`check_alps_representable`.
    directory : str or path
        Directory of the files.
    name : str, default="qalma"
        Prefix of the files.
    parameters : mapping or sequence of mappings, optional
        Parameters of the application (``temperature``, ``SWEEPS``, ...). A
        sequence defines one task per element.
    graph : {"auto", "library", "explicit"}, default="auto"
        ``"library"`` refers to the graph by name, and fails if the graph is
        not the same as the one in ALPS 2.3.0. ``"explicit"`` always writes
        the graph out. ``"auto"`` uses the first if possible.
    seed : int, optional
        The ``SEED`` of the first task. The task ``i`` (from 0) uses
        ``seed + i``. If it is omitted, ``SEED`` is not written.
    models_lib_file : str
        Model library that gives the defaults of the model.

    Returns
    -------
    AlpsJob
        The files that were written.

    Raises
    ------
    AlpsExportError
        If the system cannot be exported, or ``graph="library"`` does not
        apply.
    """
    if graph not in ("auto", "library", "explicit"):
        raise ValueError(
            f"graph must be 'auto', 'library' or 'explicit'. Got {graph!r}."
        )
    base = alps_parameters(system, models_lib_file=models_lib_file)
    system_graph = system.spec["graph"]
    by_name = graph != "explicit" and _library_graph_matches(system_graph)
    if graph == "library" and not by_name:
        raise AlpsExportError(
            f"The graph {system_graph.name!r} is not the same as a graph of the "
            "library of ALPS 2.3.0. Use graph='explicit'."
        )
    _check_file_name(name)
    directory = os.fspath(directory)
    os.makedirs(directory, exist_ok=True)
    library = None
    if not by_name:
        library_name = f"{name}.lattices.xml"
        library = write_alps_lattice_library(
            os.path.join(directory, library_name), system_graph
        )
        base["LATTICE_LIBRARY"] = library_name

    if parameters is None:
        extra: Sequence[Mapping[str, Any]] = [{}]
    elif isinstance(parameters, Mapping):
        extra = [parameters]
    else:
        extra = list(parameters)
    tasks = []
    for number, values in enumerate(extra):
        task = dict(base)
        if seed is not None:
            task["SEED"] = seed + number
        task.update(values)
        tasks.append(task)
    job = write_alps_job(directory, name, tasks)
    job.lattice_library = library
    return job
