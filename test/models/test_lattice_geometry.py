"""Positions of the sites of the lattices of the library."""

import itertools

import numpy as np
import pytest

from qalma import graph_from_alps_xml

PARMS = {"L": 4, "W": 4, "H": 4, "a": 1, "b": 1, "c": 1}


def _build(name, **parms):
    return graph_from_alps_xml(name=name, parms={**PARMS, **parms})


def _distance(graph, src, dst):
    """Distance between two sites, with the minimum image convention."""
    lattice = graph.lattice
    delta = np.asarray(graph.nodes[dst]["coords"]) - graph.nodes[src]["coords"]
    shifts = [(-1, 0, 1) if bc == "periodic" else (0,) for bc in lattice["boundary"]]
    result = np.inf
    for image in itertools.product(*shifts):
        shifted = delta.copy()
        for n, extent, vector in zip(image, lattice["extents"], lattice["basis"]):
            shifted[: len(vector)] += n * extent * np.asarray(vector, dtype=float)
        result = min(result, np.linalg.norm(shifted))
    return result


@pytest.mark.parametrize(
    "name,lengths",
    [
        ("chain lattice", {"0": 1}),
        ("square lattice", {"0": 1}),
        ("open triangular lattice", {"0": 1}),
        ("triangular lattice", {"0": 1}),
        ("simple cubic lattice", {"0": 1}),
        ("Kagome lattice", {"0": 0.5}),
        ("honeycomb lattice", {t: 1 / np.sqrt(3) for t in "012"}),
        ("triangular strip open", {t: 1 for t in "0123"}),
        ("triangular strip periodic", {t: 1 for t in "0123"}),
        ("2 band chain lattice", {t: 1 for t in "012"}),
        ("coupled ladders", {"0": 1, "1": 0.5, "2": 0.5}),
    ],
)
def test_bond_lengths(name, lengths):
    graph = _build(name)
    assert set(graph.edges) == set(lengths)
    for bond_type, bonds in graph.edges.items():
        distances = [_distance(graph, *bond) for bond in bonds]
        assert np.allclose(distances, lengths[bond_type]), bond_type


@pytest.mark.parametrize("name", ["square lattice", "2 band chain lattice"])
def test_coordinates_are_reproducible(name):
    first, second = _build(name), _build(name)
    for node, attr in first.nodes.items():
        assert np.array_equal(attr["coords"], second.nodes[node]["coords"])


def test_vertex_coordinates_are_in_the_lattice_basis():
    graph = _build("Kagome lattice", a=2)
    delta = graph.nodes["3[0, 0]"]["coords"] - graph.nodes["1[0, 0]"]["coords"]
    assert np.allclose(delta, [0.5, np.sqrt(3) / 2])


def test_cell_translations_follow_the_basis():
    """In a strip over a chain, the cells are shifted along x only."""
    graph = _build("triangular strip open")
    delta = graph.nodes["2[1]"]["coords"] - graph.nodes["2[0]"]["coords"]
    assert np.allclose(delta, [1, 0])


def test_boundary_data_and_subgraph():
    graph = _build("open ladder", L=3, W=2)
    assert graph.lattice["extents"] == [3, 2]
    assert graph.lattice["boundary"] == ["open", "open"]
    sites = frozenset(list(graph.nodes)[:2])
    subgraph = graph.subgraph(sites)
    assert subgraph.lattice == graph.lattice
    assert subgraph.parms == graph.parms
    for site in sites:
        assert np.array_equal(
            subgraph.nodes[site]["coords"], graph.nodes[site]["coords"]
        )
