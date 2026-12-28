"""Graphs and conversions from ALPS.

``GraphDescriptor`` stores information about the graph geometry
over which the quantum system to be simulated is defined is stored.
This includes the different kind of sites, the edge liking among them,
their coordinates, the underlying lattice structure, and "loops"
used to define loop operators.

* ``list_geometries_in_alps_xml``:
  list the graph geometries defined in an ALPS XML library file.
* ``graph_from_alps_xml``:
  create a ``GraphDescriptor`` from an ALPS XML library file and
  the parameters provided.

"""

import logging
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

from qalma.settings import LATTICE_LIB_FILE
from qalma.utils import eval_expr, find_ref, next_name

logger = logging.getLogger(__name__)

__all__ = [
    "GraphDescriptor",
    "graph_from_alps_xml",
    "list_geometries_in_alps_xml",
]


def list_geometries_in_alps_xml(filename: str = LATTICE_LIB_FILE) -> Tuple[str, ...]:
    """List all the graph names in a lattice.xml ALPS file."""
    result = []
    xmltree = ET.parse(filename)
    lattices = xmltree.getroot()

    for graph in lattices.findall("./GRAPH"):
        name = graph.attrib.get("name", "")
        if name:
            result.append(name)

    # Otherwise, try with a lattice
    for lat in lattices.findall("./LATTICEGRAPH"):
        name = lat.attrib.get("name", "")
        if name:
            result.append(name)
    return tuple(result)


_BOUNDARY_TYPES = ("open", "periodic")


def _resolve_ref(node: ET.Element, root: ET.Element) -> ET.Element:
    """Like ``find_ref``, but fail if the reference is not defined.

    ``find_ref`` returns the node itself when ``ref`` is not found, which
    silently produces an empty lattice or unit cell if the name has a typo.
    """
    ref = node.attrib.get("ref")
    resolved = find_ref(node, root)
    if ref is not None and resolved is node:
        available = [n.attrib.get("name", "") for n in root.findall("./" + node.tag)]
        raise ValueError(
            f"<{node.tag} ref={ref!r}> refers to a {node.tag} that is not "
            f"defined in the library. Available: {', '.join(map(repr, available))}."
        )
    return resolved


def _parse_offset(
    text: Optional[str], dimension: int, where: str, pad: bool = False
) -> List[int]:
    """Parse the ``offset`` attribute of a vertex reference.

    The offset is a list of integers, one for each direction of the lattice.
    An empty offset means no displacement. If ``pad`` is true, a shorter
    offset is completed with zeros. Otherwise, the number of components must
    be ``dimension``.
    """
    if not text or not text.strip():
        return dimension * [0]
    try:
        offset = [int(c) for c in text.split()]
    except ValueError:
        raise ValueError(
            f"{where}: offset {text!r} must be a list of integers separated by blanks."
        ) from None
    too_short = len(offset) < dimension and not pad
    if too_short or len(offset) > dimension:
        raise ValueError(
            f"{where}: offset {text!r} has {len(offset)} component(s), but the "
            f"unit cell has dimension {dimension}: give one integer for each "
            "direction of the lattice. If the offsets are right, check that the "
            "dimension of the <UNITCELL> is that of the lattice it is built over."
        )
    return offset + (dimension - len(offset)) * [0]


def _direction_index(items: dict, dim: int, tag: str, cell_name: str) -> int:
    """Zero-based index of the direction given by the ``dimension`` attribute."""
    text = items.get("dimension", "1")
    try:
        direction = int(text)
    except ValueError:
        raise ValueError(
            f"<{tag} dimension={text!r}>: the dimension must be an integer."
        ) from None
    if not 1 <= direction <= dim:
        raise ValueError(
            f'<{tag} dimension="{direction}"> is out of range: the unit cell '
            f"{cell_name!r} has dimension {dim}, so the directions are "
            f"1..{dim}. The dimension of the unit cell must be that of the "
            "lattice it is built over."
        )
    return direction - 1


def _check_unitcell(unitcell: dict, node: ET.Element) -> None:
    """Check the consistency of a unit cell descriptor.

    Raises ``ValueError`` if the number of vertices is not the one declared
    or if edges or loops refer to vertices that are not defined, and warns
    if only some vertices have coordinates.
    """
    cell_name = unitcell["name"]
    vertices = unitcell["vertices"]
    declared = node.attrib.get("vertices")
    if declared is not None:
        try:
            n_declared = int(declared)
        except ValueError:
            raise ValueError(
                f"UNITCELL {cell_name!r}: vertices={declared!r} is not an integer."
            ) from None
        if n_declared != len(vertices):
            raise ValueError(
                f"UNITCELL {cell_name!r} declares vertices={declared!r}, "
                f"but it defines {len(vertices)} <VERTEX> elements."
            )

    known = ", ".join(vertices) or "none"

    def check_vertex(vertex: str, where: str):
        if vertex not in vertices:
            raise ValueError(
                f"UNITCELL {cell_name!r}: {where} refers to the vertex "
                f"{vertex!r}, which is not defined. Vertices are numbered from "
                f"1 in the order of the <VERTEX> elements. Defined vertices: {known}."
            )

    for e_type, edge_list in unitcell["edges"].items():
        for edge in edge_list:
            check_vertex(edge["src"], f"<EDGE type={e_type!r}> (source)")
            check_vertex(edge["tgt"], f"<EDGE type={e_type!r}> (target)")
    for l_type, loop_list in unitcell["loops"].items():
        for loop in loop_list:
            for loop_node in loop["nodes"]:
                check_vertex(loop_node["vertex"], f"<LOOP type={l_type!r}>")

    with_coords = [name for name, attrs in vertices.items() if attrs.get("coords")]
    if 0 < len(with_coords) < len(vertices):
        missing = [name for name in vertices if name not in with_coords]
        logger.warning(
            "UNITCELL %r: only some vertices have <COORDINATE>. Vertices "
            "without coordinates: %s.",
            cell_name,
            ", ".join(missing),
        )


def graph_from_alps_xml(
    filename: str = LATTICE_LIB_FILE,
    name: str = "rectangular lattice",
    parms: Optional[Dict[str, Any]] = None,
) -> "GraphDescriptor":
    """
    Build a ``GraphDescriptor`` from the library.

    Load from `filename` xml library a Graph or LatticeGraph of name `name`,
    using `parms` as parameters.

    Raises
    ------
    ValueError
        If the library has no graph or lattice graph called `name`. See
        :func:`list_geometries_in_alps_xml` for the available names.
    """
    xmltree = ET.parse(filename)
    lattices = xmltree.getroot()
    if parms is None:
        parms = {}

    def build_lattice_positions(extents: List):
        """Build the indices for each lattice position."""
        cells = []
        dim = len(extents)
        curr_coords = (dim + 1) * [0]
        while True:
            cells.append(tuple(curr_coords[:-1]))
            d_int = 0
            curr_coords[d_int] += 1
            while d_int < dim and curr_coords[d_int] == extents[d_int]:
                curr_coords[d_int] = 0
                d_int += 1
                curr_coords[d_int] += 1

            if curr_coords[-1]:
                break
        return cells

    def complete_periodic_or_none(coords, extents, bcs) -> Optional[List[int]]:
        """Complete missing coordinates.

        If coords are out of the extents limits, check if the site has a
        periodic image.

        If it has, return it. Otherwise return None.
        """
        new_coords = list(coords)
        for d_int, extent in enumerate(extents):
            if 0 <= coords[d_int] < extent:
                continue
            if bcs[d_int] == "periodic":
                new_coords[d_int] = new_coords[d_int] % extent
            else:
                return None
        return new_coords

    def process_coordinates(
        text: Optional[str] = None, node_parms: Optional[dict] = None
    ) -> Optional[list]:
        """Parse a space-separated coordinate string into a list of floats.

        Parameters
        ----------
        text : str or None, optional
            Space-separated coordinate expressions, possibly containing
            parameter references. Returns ``None`` if ``text`` is empty
            or ``None``.
        node_parms : dict, optional
            The parameters of the node that contains the expressions: the
            defaults declared in the XML updated with the user values.
            If not given, only the values passed by the user are used.

        Returns
        -------
        list[float] or None
            Evaluated coordinate values, or ``None`` if no text is given.

        """
        if text:
            coords_expr = text.split()
            try:
                values = parms if node_parms is None else node_parms
                return [eval_expr(c.strip(), values) for c in coords_expr]
            except SyntaxError:
                logger.error("%s are not valid coordinates.", coords_expr)
                raise
        return None

    def process_graph(node, parms):
        """Process a <GRAPH> node."""
        g_items = node.attrib
        parms = process_parms(node, parms)
        num_vertices = int(g_items["vertices"])
        vertices = {}
        edges = {}
        loops = {}
        default_vertex = {"type": "0", "coords": None}

        for vert in node.findall("./VERTEX"):
            v_items = process_vertex(vert, parms)
            v_name = v_items.pop("id", None) or next_name(vertices)
            vertices[v_name] = v_items

        while len(vertices) < num_vertices:
            vertices[next_name(vertices)] = default_vertex.copy()

        for edge in node.findall("./EDGE"):
            edge_items = edge.attrib
            edge_type = edge_items.pop("type", "0")
            edges.setdefault(edge_type, []).append(
                (
                    edge_items["source"],
                    edge_items["target"],
                )
            )

        for loop_descr in node.findall("./LOOP"):
            loop_dict = process_loop_graph(loop_descr, parms)
            loop_type = loop_dict.pop("type", "0")
            loops.setdefault(loop_type, []).append(loop_dict)

        return GraphDescriptor(
            name=name, nodes=vertices, edges=edges, loops=loops, parms=parms
        )

    def process_lattice(node, parms):
        """Process a <LATTICE> node."""
        parms = process_parms(node, parms)
        lattice = {"basis": [], "reciprocal_basis": []}
        lattice["dimension"] = int(node.attrib.get("dimension", 0))
        lattice["name"] = node.attrib.get("name", "")
        basis = lattice["basis"]
        reciprocal_basis = lattice["reciprocal_basis"]

        for b_desc in node.findall("./BASIS"):
            for vert in b_desc.findall("./VECTOR"):
                coords = process_coordinates(vert.text, parms)
                basis.append(coords)

        for b_desc in node.findall("./RECIPROCALBASIS"):
            for vec in b_desc.findall("./VECTOR"):
                coords = process_coordinates(vec.text, parms)
                reciprocal_basis.append(coords)

        return lattice

    def process_latticegraph(node, parms):
        """Process a <LATTICEGRAPH> node."""
        parms = process_parms(node, parms)
        graph_name = node.attrib.get("name", "")
        unitcell = []
        lattice = None
        vertices = {}
        edges = {}
        loops = {}

        for uc_desc in node.findall("./UNITCELL"):
            assert len(unitcell) == 0, "UNITCELL already defined."
            uc_desc = _resolve_ref(uc_desc, lattices)
            unitcell = process_unitcell(uc_desc, parms)

        if not unitcell:
            raise ValueError(f"LATTICEGRAPH {graph_name!r} has no <UNITCELL>.")

        dim = unitcell["dimension"]
        cell_name = unitcell["name"]

        for fl_desc in node.findall("./FINITELATTICE"):
            parms = process_parms(fl_desc, parms)
            extents = [1]
            bcs = ["open"]
            if dim:
                bcs = dim * bcs
                for bc_desc in fl_desc.findall("./BOUNDARY"):
                    bc_items = bc_desc.attrib
                    if "dimension" in bc_items:
                        c_dim = _direction_index(bc_items, dim, "BOUNDARY", cell_name)
                        bcs[c_dim] = bc_items.get("type", bcs[c_dim])
                    else:
                        bcs = dim * [bc_items.get("type", bcs[0])]

                for bc in bcs:
                    if bc not in _BOUNDARY_TYPES:
                        # Any other value would be treated as open
                        raise ValueError(
                            f"<BOUNDARY type={bc!r}> is not valid. Use one of: "
                            f"{', '.join(_BOUNDARY_TYPES)}."
                        )

                extents = dim * [1]
                sized = set()
                for ext in fl_desc.findall("./EXTENT"):
                    ext_items = ext.attrib
                    c_dim = _direction_index(ext_items, dim, "EXTENT", cell_name)
                    size = ext_items.get("size", extents[c_dim])
                    while size in parms:
                        size = parms[size]
                    try:
                        extents[c_dim] = int(size)
                    except (TypeError, ValueError):
                        raise ValueError(
                            f'<EXTENT dimension="{c_dim + 1}" size={size!r}>: '
                            "the size must be an integer or the name of a "
                            f"parameter. Parameters given: {sorted(parms)}."
                        ) from None
                    if extents[c_dim] < 1:
                        raise ValueError(
                            f'<EXTENT dimension="{c_dim + 1}">: the size must be '
                            f"positive, not {extents[c_dim]}."
                        )
                    sized.add(c_dim)
                for c_dim in range(dim):
                    if c_dim not in sized:
                        logger.warning(
                            "LATTICEGRAPH %r: no <EXTENT> for dimension %d. "
                            "Using size 1.",
                            graph_name,
                            c_dim + 1,
                        )

            for lat_entry in fl_desc.findall("./LATTICE"):
                lattice = process_lattice(_resolve_ref(lat_entry, lattices), parms)

        if lattice is None:
            raise ValueError(
                f"LATTICEGRAPH {graph_name!r} needs a <FINITELATTICE> "
                "containing a <LATTICE>."
            )

        lattice_dim = lattice["dimension"] or len(lattice["basis"])
        if lattice_dim != dim:
            raise ValueError(
                f"The unit cell {cell_name!r} has dimension {dim}, but the "
                f"lattice {lattice['name']!r} has dimension {lattice_dim}. "
                "The dimension of the unit cell is that of the lattice, not "
                "the number of components of the coordinates of its vertices "
                "(which may be larger). It also sets the number of components "
                "of the offsets of the edges."
            )

        # Size and boundary conditions, needed to evaluate distances
        lattice["extents"] = list(extents)
        lattice["boundary"] = list(bcs)

        # Build a list of cells
        assert isinstance(
            bcs, (tuple, list)
        ), f"type of bcs is {type(bcs)}, not a list."

        cells = build_lattice_positions(extents)

        # Add the vertices associated to each cell
        cell_vertices = unitcell["vertices"]
        lattice_basis = [np.array(v) for v in lattice["basis"]]
        for cell in cells:
            for vertex, v_attr in cell_vertices.items():
                coords = v_attr.get("coords", None)
                if coords is not None:
                    v_attr = v_attr.copy()
                    v_attr["coords"] = _cell_position(cell, lattice_basis, coords)

                vertices[f"{vertex}{list(cell)}"] = v_attr

        # Add inhomogeneous vertices
        for inhomogeneous in node.findall("./INHOMOGENEOUS"):
            for v_desc in inhomogeneous.findall("VERTEX"):
                v_items = process_vertex(v_desc, parms)
                v_name = v_items.get("name", None) or next_name(vertices, 1, "defect_")
                vertices[v_name] = v_items

        # Build loops
        cell_loops = unitcell["loops"]
        for loop_type, loop_desc_list in cell_loops.items():
            loop_list = []
            for cell in cells:
                # Loop over nodes in a loop
                for loop_descr in loop_desc_list:
                    loop_sites = []
                    skip = False
                    for node_descr in loop_descr["nodes"]:
                        node_vertex = node_descr["vertex"]
                        node_offset = node_descr["offset"]
                        src = list(u + d for u, d in zip(cell, node_offset))
                        src = complete_periodic_or_none(src, extents, bcs)
                        if src is None:
                            skip = True
                            break
                        loop_sites.append(f"{node_vertex}{src}")
                    # If the loop goes beyond the lattice,
                    # don't add it.
                if skip:
                    continue
                loop_list.append(loop_sites)
            loops[loop_type] = loop_list

        # Build edges
        cell_edges = unitcell["edges"]
        for e_type, bond_desc_list in cell_edges.items():
            bonds = []
            for cell in cells:
                for bnd_desc in bond_desc_list:
                    src_name = bnd_desc["src"]
                    src = list(u + d for u, d in zip(cell, bnd_desc["offset_src"]))
                    src = complete_periodic_or_none(src, extents, bcs)
                    tgt_name = bnd_desc["tgt"]
                    tgt = list(u + d for u, d in zip(cell, bnd_desc["offset_tgt"]))
                    tgt = complete_periodic_or_none(tgt, extents, bcs)

                    if src is None or tgt is None:
                        continue
                    new_bond = (
                        f"{src_name}{src}",
                        f"{tgt_name}{tgt}",
                    )
                    bonds.append(new_bond)
            n_self = sum(1 for bond_src, bond_tgt in bonds if bond_src == bond_tgt)
            if n_self:
                logger.warning(
                    "LATTICEGRAPH %r: %d edge(s) of type %r link a site with "
                    "itself. This happens when a periodic direction has size 1.",
                    graph_name,
                    n_self,
                    e_type,
                )
            edges[e_type] = bonds

        return GraphDescriptor(
            name=name,
            nodes=vertices,
            edges=edges,
            loops=loops,
            lattice=lattice,
            parms=parms,
        )

    def process_parms(node, parms):
        """Process the <PARAMETER>s nodes."""
        default_parms = {}
        for parameter in node.findall("./PARAMETER"):
            key_vals = parameter.attrib
            default_parms[key_vals["name"]] = key_vals["default"]
        default_parms.update(parms)
        return default_parms

    def process_edge_unitcell(e_desc, _parms, dimension):
        """Parse Edge descriptor.

        Parse an ``<EDGE>`` node from a ``<UNITCELL>`` into an edge
        descriptor.

        Parameters
        ----------
        e_desc : xml.etree.ElementTree.Element
            The ``<EDGE>`` XML node.
        _parms : dict
            Parameters (reserved for future use).
        dimension : int
            Spatial dimension of the unit cell, used to pad missing offsets
            with zeros.

        Returns
        -------
        dict
            Edge descriptor with keys ``"src"``, ``"tgt"``,
            ``"offset_src"``, and ``"offset_tgt"``.

        """
        e_items = e_desc.attrib
        e_type = e_items.get("type", "0")
        e_src = e_items.get("source", "0")
        e_tgt = e_items.get("target", "0")
        e_offset_src = ""
        e_offset_tgt = ""
        for src in e_desc.findall("./SOURCE"):
            src_items = src.attrib
            e_src = src_items.get("vertex", e_src)
            e_offset_src = src_items.get("offset", e_offset_src)
        for tgt in e_desc.findall("./TARGET"):
            tgt_items = tgt.attrib
            e_tgt = tgt_items.get("vertex", e_tgt)
            e_offset_tgt = tgt_items.get("offset", e_offset_tgt)

        e_offset_src = _parse_offset(
            e_offset_src, dimension, f"<EDGE type={e_type!r}> source {e_src!r}"
        )
        e_offset_tgt = _parse_offset(
            e_offset_tgt, dimension, f"<EDGE type={e_type!r}> target {e_tgt!r}"
        )

        result = {
            "type": e_type,
            "src": e_src,
            "tgt": e_tgt,
            "offset_src": e_offset_src,
            "offset_tgt": e_offset_tgt,
        }
        return result

    def process_loop_graph(l_desc, _parms):
        """Parse a loop descriptor from a graph.

        Parse a ``<LOOP>`` node from a ``<GRAPH>`` into a loop descriptor.

        Parameters
        ----------
        l_desc : xml.etree.ElementTree.Element
            The ``<LOOP>`` XML node.
        _parms : dict
            Parameters (reserved for future use).

        Returns
        -------
        dict
            Loop descriptor with keys ``"type"`` and ``"nodes"``, where
            each node is a dict with key ``"vertex"``.

        """
        l_items = l_desc.attrib
        l_type = l_items.get("type", "0")
        nodes = []
        for node in l_desc.findall("./NODE"):
            node_items = node.attrib
            l_src = node_items.get("vertex", "")
            nodes.append({"vertex": l_src})

        return {"type": l_type, "nodes": nodes}

    def process_loop_unitcell(l_desc, _parms, dimension):
        """Parse loop descriptor from a unit cell.

        Parse a ``<LOOP>`` node from a ``<UNITCELL>`` into a loop
        descriptor.

        Like :func:`process_loop_graph` but also extracts per-node unit-cell
        offsets and pads them to ``dimension`` components.

        Parameters
        ----------
        l_desc : xml.etree.ElementTree.Element
            The ``<LOOP>`` XML node.
        _parms : dict
            Parameters (reserved for future use).
        dimension : int
            Spatial dimension used to pad missing offset components with zeros.

        Returns
        -------
        dict
            Loop descriptor with keys ``"type"`` and ``"nodes"``, where each
            node is a dict with keys ``"vertex"`` and ``"offset"``.

        """
        l_items = l_desc.attrib
        l_type = l_items.get("type", "0")
        nodes = []
        for node in l_desc.findall("./NODE"):
            node_items = node.attrib
            l_src = node_items.get("vertex", "")
            l_offset = _parse_offset(
                node_items.get("offset", ""),
                dimension,
                f"<LOOP type={l_type!r}> node {l_src!r}",
                pad=True,
            )
            nodes.append({"vertex": l_src, "offset": l_offset})

        return {"type": l_type, "nodes": nodes}

    def process_unitcell(node, parms):
        """Parse a ``<UNITCELL>`` node into a unit-cell descriptor dict.

        Processes vertices, edges, and loops, resolving parameter references.
        Edges and loops are grouped by type into lists.

        Parameters
        ----------
        node : xml.etree.ElementTree.Element
            The ``<UNITCELL>`` XML node.
        parms : dict
            Parameters inherited from the parent context.

        Returns
        -------
        dict
            Unit-cell descriptor with keys ``"name"``, ``"dimension"``,
            ``"vertices"``, ``"edges"``, and ``"loops"``.

        """
        parms = process_parms(node, parms)
        vertices = {}
        edges = {}
        loops = {}
        unitcell = {"vertices": vertices, "edges": edges, "loops": loops}
        dimension = int(node.attrib.get("dimension", 0))
        unitcell["dimension"] = dimension
        unitcell["name"] = node.attrib.get("name", "")

        for v_desc in node.findall("./VERTEX"):
            v_items = process_vertex(v_desc, parms)
            name = v_items.pop("name", None) or next_name(vertices)
            vertices[name] = v_items

        for e_desc in node.findall("./EDGE"):
            edge_dict = process_edge_unitcell(e_desc, parms, dimension)
            e_type = edge_dict.pop("type", None) or next_name(edges)
            edge_type_list = edges.get(e_type, [])
            edge_type_list.append(edge_dict)
            edges[e_type] = edge_type_list

        for loop_desc in node.findall("./LOOP"):
            loop_dict = process_loop_unitcell(loop_desc, parms, dimension)
            l_type = loop_dict.pop("type", None) or next_name(loops)
            loop_type_list = loops.get(l_type, [])
            loop_type_list.append(loop_dict)
            loops[l_type] = loop_type_list

        _check_unitcell(unitcell, node)
        return unitcell

    def process_vertex(node, node_parms):
        """Process a <VERTEX> node."""
        v_attributes = node.attrib
        v_attributes["type"] = v_attributes.get("type", "0")
        v_attributes["coords"] = None
        # Site parameters of the vertex, used by the long-range terms
        for parameter in node.findall("./PARAMETER"):
            name_parm = parameter.attrib["name"].replace("'", "_prima")
            v_attributes[name_parm] = parameter.attrib["default"]
        for coord_desc in node.findall("./COORDINATE"):
            v_attributes["coords"] = process_coordinates(coord_desc.text, node_parms)
        return v_attributes

    n_defined = sum(
        1
        for tag in ("GRAPH", "LATTICEGRAPH")
        for desc in lattices.findall("./" + tag)
        if desc.attrib.get("name") == name
    )
    if n_defined > 1:
        logger.warning(
            "The library %s defines %d geometries called %r. Using the first one.",
            filename,
            n_defined,
            name,
        )

    # Try to find a graph
    for graph_desc in lattices.findall("./GRAPH"):
        if ("name", name) in graph_desc.items():
            return process_graph(graph_desc, parms)

    # Otherwise, try with a lattice
    for lat_desc in lattices.findall("./LATTICEGRAPH"):
        if ("name", name) in lat_desc.items():
            return process_latticegraph(lat_desc, parms)

    raise ValueError(
        f"The library {filename} has no geometry called {name!r}. "
        f"Available geometries: {', '.join(list_geometries_in_alps_xml(filename))}."
    )


def _cell_position(cell, basis: list, coords) -> np.ndarray:
    """Cartesian position of a vertex of the unit cell placed at ``cell``.

    As in ALPS, the coordinates of a vertex are given in the basis of the
    lattice: the position is ``sum_k (cell[k] + coords[k]) * basis[k]``. The
    components of ``coords`` beyond the dimension of the lattice (e.g. the
    second leg of a strip built over a chain) are Cartesian components,
    taken as they are.
    """
    dim = len(basis)
    size = max([len(coords)] + [len(vector) for vector in basis])
    position = np.zeros(size)
    for k, vector in enumerate(basis):
        component = cell[k] + (coords[k] if k < len(coords) else 0.0)
        position[: len(vector)] += component * np.asarray(vector, dtype=float)
    position[dim : len(coords)] += np.asarray(coords[dim:], dtype=float)
    return position


def _bond_type_index(bond_type, position: int) -> int:
    """Return the integer index of a bond type, used to weigh its coupling.

    Types that are (or can be read as) non-negative integers, like ``"0"``
    or ``"2"``, are used as they are. Otherwise, the position of the type
    among the types of the graph is used.
    """
    try:
        return max(int(bond_type), 0)
    except (TypeError, ValueError):
        return position


def _layout_energy_and_gradient(free_coords, fixed_coords, n_free, pairs, trap):
    """Energy of the layout and its gradient with respect to the free nodes.

    The first ``n_free`` rows of the full coordinate array are free.
    """
    softening = 1e-3
    coords = np.vstack([free_coords.reshape(n_free, -1), fixed_coords])
    delta = coords[:, None, :] - coords[None, :, :]
    r2 = (delta**2).sum(axis=-1) + softening**2
    inv_r = r2**-0.5
    np.fill_diagonal(inv_r, 0.0)
    energy = 0.5 * inv_r.sum()
    grad = -((inv_r / r2)[:, :, None] * delta).sum(axis=1)

    src, dst, stiffness = pairs
    if len(src):
        bond_delta = coords[src] - coords[dst]
        energy += 0.5 * np.sum(stiffness * (bond_delta**2).sum(axis=-1))
        force = stiffness[:, None] * bond_delta
        np.add.at(grad, src, force)
        np.add.at(grad, dst, -force)

    free = coords[:n_free]
    energy += 0.5 * trap * np.sum(free**2)
    grad_free = grad[:n_free] + trap * free
    return energy, grad_free.ravel()


def _same_nodes(nodes: dict, other: dict) -> bool:
    """Compare the nodes of two graphs, whose coordinates can be arrays."""
    if nodes.keys() != other.keys():
        return False
    return all(_same_node(attrs, other[name]) for name, attrs in nodes.items())


def _same_node(attrs: Optional[dict], other: Optional[dict]) -> bool:
    """Compare the attributes of two nodes."""
    if attrs is None or other is None:
        return attrs is other
    return attrs.keys() == other.keys() and all(
        np.array_equal(val, other[key]) for key, val in attrs.items()
    )


class GraphDescriptor:
    """A description of a Graph."""

    name: str
    nodes: dict
    edges: dict
    parms: dict
    subgraphs: dict
    #: ``True`` if the order of the nodes was chosen to be the order of the
    #: chain of the matrix product states (see ``site_order`` in
    #: :func:`qalma.model.build_system`).
    chain_order: bool = False

    def __init__(
        self,
        name: str,
        nodes: dict,
        edges: Optional[dict] = None,
        loops: Optional[dict] = None,
        lattice: Optional[dict] = None,
        parms: Optional[dict] = None,
    ):
        """
        Initialize a GraphDescriptor.

        Parameters
        ----------
        name : str
            Human-readable name of the graph (e.g. ``"open chain"``).
        nodes : dict
            Mapping from node name to node attributes (type, coordinates, etc.).
        edges : dict or None
            Mapping from edge type to list of edge descriptors. Each descriptor
            has keys ``"src"``, ``"tgt"``, and optionally ``"offset_src"`` /
            ``"offset_tgt"`` for periodic lattices.
        loops : dict or None
            Mapping from loop type to list of loop descriptors. Each descriptor
            has keys ``"type"`` and ``"nodes"``.
        lattice : dict or None, optional
            Unit-cell and Bravais lattice data for periodic lattices. ``None``
            for finite graphs. Default is ``None``.
        parms : dict or None, optional
            Model parameters used when building the graph. Default is ``None``.

        """
        self.name = name
        self.nodes = nodes
        self.edges = edges or {}
        self.loops = loops or {}
        self.lattice = lattice or None
        self.parms = parms or {}
        self.complete_coordinates()
        self.subgraphs = {}

    def __getstate__(self):
        """Get state."""
        # Copy the object's state and exclude _subsystems_cache
        state = {
            key: {} if key == "subgraphs" else val for key, val in self.__dict__.items()
        }
        return state

    def __setstate__(self, state):
        """Set state."""
        self.__dict__.update(state)

    def __eq__(self, other):
        """Check equality."""
        # To be the same, two GraphDescriptors
        # should have the same `name`, `nodes`,
        # `loops`, `edges` and `parms`.
        assert isinstance(other, GraphDescriptor)
        if self.name != other.name:
            return False
        if not _same_nodes(self.nodes, other.nodes):
            return False
        if self.edges != other.edges:
            return False
        if self.loops != other.loops:
            return False
        if self.parms != other.parms:
            return False
        return True

    def complete_coordinates(
        self, spring: float = 1.0, trap: float = 0.01, seed: int = 0
    ):
        r"""Add coordinates to nodes without specified coordinates.

        For nodes of a lattice, the missing coordinates are built from the
        cell and the Bravais basis (see
        :meth:`_complete_lattice_coordinates`). For graphs without a lattice,
        the missing
        coordinates are chosen by minimizing the energy

        .. math::

            E = \sum_{i<j} \frac{1}{|x_i-x_j|}
              + \sum_{(i,j)\in\mathrm{bonds}}
                \frac{k_{t_{ij}}}{2} |x_i-x_j|^2
              + \frac{\kappa}{2}\sum_{i}|x_i|^2,

        where all the pairs of nodes repel each other, nodes linked by a bond
        of type :math:`t` are connected by a spring with constant
        :math:`k_t = k_0/(1+t)^2`, and the last term is a weak harmonic trap
        (acting only on the nodes with no coordinates) that keeps unconnected
        nodes and components at a finite distance. Nodes that already have
        coordinates are kept fixed, and still interact with the others.

        Parameters
        ----------
        spring : float, optional
            Spring constant :math:`k_0` of the bonds of type 0. Default is 1.
        trap : float, optional
            Strength :math:`\kappa` of the confining term. Default is 0.01.
        seed : int, optional
            Seed of the random initial positions, so that the layout is
            reproducible. Default is 0.

        """
        nodes = self.nodes
        lattice = self.lattice
        if lattice is not None:
            self._complete_lattice_coordinates(seed)
            return

        free_names = [
            name for name, n_attr in nodes.items() if n_attr.get("coords") is None
        ]
        if not free_names:
            return
        fixed_names = [name for name in nodes if name not in set(free_names)]
        # Dimension of the layout: that of the existing coordinates, with at
        # least two components (one-dimensional coordinates are extended with
        # zeros for the layout; the stored ones are not modified).
        fixed_list = [
            np.asarray(nodes[name]["coords"], dtype=float) for name in fixed_names
        ]
        dim = max([2] + [len(c) for c in fixed_list])
        fixed_coords = np.zeros((len(fixed_list), dim))
        for row, coords in zip(fixed_coords, fixed_list):
            row[: len(coords)] = coords
        n_free = len(free_names)

        # Bonds as (source, target, stiffness), with indices over the list
        # ``free_names + fixed_names``.
        index = {name: i for i, name in enumerate(free_names + fixed_names)}
        src, dst, stiffness = [], [], []
        for position, (b_type, bonds) in enumerate(self.edges.items()):
            k_bond = spring / (1 + _bond_type_index(b_type, position)) ** 2
            for bond in bonds:
                i, j = index.get(bond[0]), index.get(bond[1])
                if i is None or j is None or i == j:
                    continue
                src.append(i)
                dst.append(j)
                stiffness.append(k_bond)
        pairs = (
            np.array(src, dtype=int),
            np.array(dst, dtype=int),
            np.array(stiffness),
        )

        # Random start in a box of volume proportional to the number of nodes.
        rng = np.random.default_rng(seed)
        side = (len(nodes) + 1) ** (1.0 / dim)
        start = side * (rng.random((n_free, dim)) - 0.5)
        if n_free == 1 and not fixed_names:
            start = np.zeros((1, dim))
        else:
            result = minimize(
                _layout_energy_and_gradient,
                start.ravel(),
                args=(fixed_coords, n_free, pairs, trap),
                jac=True,
                method="L-BFGS-B",
            )
            start = result.x.reshape(n_free, dim)

        for name, coords in zip(free_names, start):
            n_attr = nodes[name].copy()
            n_attr["coords"] = coords
            # A layout to draw the graph, not the physical positions
            n_attr["generated_coords"] = True
            nodes[name] = n_attr

    def _complete_lattice_coordinates(self, seed: int):
        """Fill the missing coordinates of the nodes of a lattice.

        A unit cell with a single vertex without coordinates places it at the
        origin of the cell. If several vertices have no coordinates, their
        positions inside the cell are unknown: they are chosen at random (with
        a fixed ``seed``, to draw the graph) and a warning is issued.
        """
        nodes = self.nodes
        lattice = self.lattice
        if lattice is None:
            return
        basis = [np.asarray(b, dtype=float) for b in lattice["basis"]]
        dim = len(basis)
        missing = [name for name, attr in nodes.items() if attr.get("coords") is None]
        if not missing:
            return
        vertices = {name.split("[")[0] for name in nodes if "[" in name}
        undeclared = sorted(
            {name.split("[")[0] for name in missing if "[" in name},
        )
        rng = np.random.default_rng(seed)
        offsets = {v: np.zeros(dim) for v in undeclared}
        unknown = bool(undeclared) and len(vertices) > 1
        if unknown:
            offsets = {v: rng.random(dim) for v in undeclared}
            logger.warning(
                "The vertices %s of %s have no coordinates: the distances "
                "between sites are not meaningful.",
                undeclared,
                self.name,
            )
        for name in missing:
            n_attr = nodes[name].copy()
            nodes[name] = n_attr
            if "[" in name:
                v_name, cell_str = name.split("[")
                cell = [int(c) for c in cell_str[:-1].strip().split(",")]
                n_attr["coords"] = _cell_position(cell, basis, offsets[v_name])
                if unknown:
                    n_attr["generated_coords"] = True
            else:
                n_attr["coords"] = rng.random(dim)
                n_attr["generated_coords"] = True

    def __repr__(self):
        """Build repr str."""
        result = (
            f"Graph {self.name}. Vertices: \n  "
            + "\n  ".join([f" {i} of type {t}" for i, t in self.nodes.items()])
            + "\nEdges"
        )

        for b_type, bnds in self.edges.items():
            result += f"\n type {b_type}:\n    " + "\n    ".join(
                f"{b[0]}-{b[1]}" for b in bnds
            )
        return result

    def draw(self, ax_mpl, node_spec=None, edge_spec=None):
        """Draw the graph over a matplotlib axis."""
        coords = {}

        if node_spec is None:
            node_spec = {}
        if edge_spec is None:
            edge_spec = {}

        default_node_spec = {
            "c": "blue",
        }
        default_edge_spec = {
            "c": "blue",
        }

        nodes = self.nodes
        edges = self.edges

        if self.lattice and self.lattice["dimension"] > 2:
            n_axes = 3 if getattr(ax_mpl, "name", "") == "3d" else 2
            for name in self.nodes:
                coords[name] = nodes[name]["coords"][:n_axes]

        elif self.lattice and self.lattice["dimension"] == 1:
            for name in self.nodes:
                if len(nodes[name]["coords"]) == 1:
                    coords[name] = np.array([nodes[name]["coords"][0], 0.0])
                else:
                    coords[name] = np.array(nodes[name]["coords"][:2])
        else:
            for name in self.nodes:
                coord_node = nodes[name]["coords"]
                if len(coord_node) == 1:
                    coord_node = np.array([coord_node[0], 0.0])
                coords[name] = coord_node[:2]

        for name, x_coord in coords.items():
            spec = node_spec.get(nodes[name]["type"], default_node_spec)
            ax_mpl.scatter(*[[u] for u in x_coord], **spec)

        for bond_type, b_list in edges.items():
            spec = edge_spec.get(bond_type, default_edge_spec)
            for src_name, tgt_name in b_list:
                src, tgt = coords[src_name], coords[tgt_name]
                # TODO: color by type t
                ax_mpl.plot(*[[u, v] for u, v in zip(src, tgt)], **spec)

    def subgraph(self, node_set: frozenset, name: str = ""):
        """Return a subgraph containing the specified nodes."""
        assert isinstance(node_set, frozenset)
        subgraph = self.subgraphs.get(node_set, None)
        if subgraph is not None:
            return subgraph

        missing = node_set.difference(self.nodes)
        if missing:
            raise KeyError(sorted(missing)[0])
        # Keep the nodes in the same order as in ``self``.
        nodes = {n: attrs for n, attrs in self.nodes.items() if n in node_set}
        edges = {
            t: [
                (
                    src,
                    dst,
                )
                for src, dst in e
                if (src in nodes) and (dst in nodes)
            ]
            for t, e in self.edges.items()
        }

        loops = {
            l_t: loop
            for l_t, loop in self.loops.items()
            if all(all(v in nodes for v in v_lst) for v_lst in loop)
        }

        subgraph = GraphDescriptor(
            name, nodes, edges, loops, lattice=self.lattice, parms=self.parms
        )
        subgraph.chain_order = self.chain_order
        self.subgraphs[node_set] = subgraph
        return subgraph

    def __add__(self, other):
        """Add two GraphDescriptors."""
        return self.union(other)

    def contains(self, other):
        """Return True if all the sites in other belongs to the graph."""
        if self is other:
            return True
        other_nodes = other.nodes
        node_set = frozenset(other_nodes)
        if self.subgraphs.get(node_set, None) is other:
            return True
        self_nodes = self.nodes
        if all(
            _same_node(self_nodes.get(node), other_nodes[node]) for node in node_set
        ):
            self.subgraphs[node_set] = other
            return True

        logger.warning(
            "nodes not coincide %s",
            [
                (self_nodes.get(node, None), other_nodes[node])
                for node in node_set
                if not _same_node(self_nodes.get(node), other_nodes[node])
            ],
        )
        return False

    def union(self, other):
        """Join two graphics."""
        if self is other or other is None:
            return self
        other_nodes = other.nodes
        nodes = self.nodes.copy()
        intersection = [site for site in nodes if site in other.nodes]
        assert all(
            _same_node(nodes[site], other_nodes[site]) for site in intersection
        ), "nodes in the intersection should be equal"
        nodes.update(other_nodes)
        edges = self.edges.copy()
        edges.update(other.edges)
        loops = self.loops.copy()
        loops.update(other.loops)
        result = GraphDescriptor(
            f"{self.name}+{other.name}",
            nodes,
            edges,
            loops,
            lattice=self.lattice if self.lattice == other.lattice else None,
            parms=self.parms if self.parms == other.parms else None,
        )
        result.chain_order = self.chain_order and other.chain_order
        result.subgraphs[frozenset(self.nodes)] = self
        result.subgraphs[frozenset(other.nodes)] = other
        return result
