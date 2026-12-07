"""Tests of the layout of graphs with no coordinates."""

import numpy as np

from qalma.geometry import GraphDescriptor


def _coords(graph):
    return np.array([attr["coords"] for attr in graph.nodes.values()])


def _chain(size, bond_type="0"):
    nodes = {str(i): {"type": "0", "coords": None} for i in range(size)}
    edges = {bond_type: [(str(i), str(i + 1)) for i in range(size - 1)]}
    return GraphDescriptor("chain", nodes, edges, None)


def test_layout_is_reproducible_and_separates_nodes():
    coords = _coords(_chain(6))
    assert np.allclose(coords, _coords(_chain(6)))
    dists = np.linalg.norm(coords[:, None] - coords[None, :], axis=-1)
    assert dists[np.triu_indices(6, 1)].min() > 0.3


def test_chain_neighbours_are_closer_than_the_ends():
    coords = _coords(_chain(6))
    neighbour = np.linalg.norm(np.diff(coords, axis=0), axis=1).max()
    assert neighbour < np.linalg.norm(coords[0] - coords[-1])


def test_weaker_bond_types_are_longer():
    nodes = {n: {"type": "0", "coords": None} for n in "abc"}
    edges = {"0": [("a", "b")], "3": [("b", "c")]}
    coords = _coords(GraphDescriptor("g", nodes, edges, None))
    assert np.linalg.norm(coords[1] - coords[2]) > np.linalg.norm(
        coords[0] - coords[1]
    )


def test_existing_coordinates_are_kept():
    fixed = np.array([1.0, 2.0])
    nodes = {"a": {"type": "0", "coords": fixed}, "b": {"type": "0", "coords": None}}
    graph = GraphDescriptor("g", nodes, {"0": [("a", "b")]}, None)
    assert np.array_equal(graph.nodes["a"]["coords"], fixed)
    assert graph.nodes["b"]["coords"].shape == (2,)


def test_existing_coordinates_are_kept_1D():
    fixed = np.array([1.0])
    nodes = {"a": {"type": "0", "coords": fixed}, "b": {"type": "0", "coords": None}}
    graph = GraphDescriptor("g", nodes, {"0": [("a", "b")]}, None)
    assert np.array_equal(graph.nodes["a"]["coords"], fixed)
    assert graph.nodes["b"]["coords"].shape == (2,)

def test_existing_coordinates_are_kept_3D():
    fixed = np.array([1.0, 0.1, 2.0])
    nodes = {"a": {"type": "0", "coords": fixed}, "b": {"type": "0", "coords": None}}
    graph = GraphDescriptor("g", nodes, {"0": [("a", "b")]}, None)
    assert np.array_equal(graph.nodes["a"]["coords"], fixed)
    assert graph.nodes["b"]["coords"].shape == (3,)


def test_isolated_nodes_stay_bounded():
    nodes = {str(i): {"type": "0", "coords": None} for i in range(4)}
    coords = _coords(GraphDescriptor("g", nodes, {}, None))
    assert np.all(np.isfinite(coords)) and np.abs(coords).max() < 100
