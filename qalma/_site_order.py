r"""Orders of the sites along a one-dimensional chain.

The order of the sites fixes the Jordan-Wigner strings of the fermionic
models and the chain of the matrix product states. Both are cheaper when the
sites that interact are close to each other. The automatic order minimizes

.. math::

    C = \sum_{b=1}^{n-1} c_b^2\;,\quad
    c_b = \sum_{p<b\le q} W_{pq}\;,

where :math:`W_{pq}` is the weight of the interaction between the sites in the
positions :math:`p` and :math:`q`, and :math:`c_b` the weight cut by the bond
:math:`b` of the chain. The search starts from the spectral (Fiedler) order of
the interaction graph and from the orders supplied by the caller, and moves one
site at a time while the cost decreases. It is a heuristic: it does not warrant
a global minimum.
"""

import itertools
import re
from typing import Iterable, List, Sequence, Tuple

import numpy as np

# Numbers in a site name. A minus sign belongs to the number only inside the
# coordinates, e.g. ``"1[-1, 0]"``.
_NUMBER = re.compile(r"((?<=[\[ ,])-\d+(?:\.\d+)?|\d+(?:\.\d+)?)")


def natural_key(name: str) -> tuple:
    """Sort key that compares the numbers in ``name`` by their value."""
    parts = _NUMBER.split(name)
    # The split alternates text (even positions) and numbers (odd positions).
    return (
        tuple(float(part) if pos % 2 else part for pos, part in enumerate(parts)),
        name,
    )


def natural_sort(names: Iterable[str]) -> List[str]:
    """Sort site names, with ``"1[2]"`` before ``"1[10]"``."""
    return sorted(names, key=natural_key)


def _cuts(weights: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Weight cut by each bond of the chain."""
    permuted = weights[np.ix_(order, order)]
    steps = permuted.sum(axis=1) - 2 * np.tril(permuted, -1).sum(axis=1)
    return np.cumsum(steps)[:-1]


def order_cost(weights: np.ndarray, order: Sequence[int]) -> float:
    """Sum over the bonds of the chain of the squares of the cut weights."""
    return float(np.sum(_cuts(weights, np.asarray(order, dtype=int)) ** 2))


def _components(weights: np.ndarray) -> List[List[int]]:
    """Connected components of the graph, ordered by their first site."""
    pending = set(range(len(weights)))
    components = []
    while pending:
        stack = [min(pending)]
        pending.remove(stack[0])
        component = []
        while stack:
            site = stack.pop()
            component.append(site)
            for other in np.flatnonzero(weights[site]).tolist():
                if other in pending:
                    pending.remove(other)
                    stack.append(other)
        components.append(sorted(component))
    return components


def _fiedler_order(weights: np.ndarray) -> List[int]:
    """Spectral order: sort by the second eigenvector of the graph Laplacian."""
    result: List[int] = []
    for component in _components(weights):
        if len(component) < 3:
            result.extend(component)
            continue
        block = weights[np.ix_(component, component)]
        values, vectors = np.linalg.eigh(np.diag(block.sum(axis=1)) - block)
        # For a degenerate eigenvalue (e.g. a square lattice) take a fixed
        # combination of its eigenvectors.
        degenerate = [
            k
            for k in range(1, len(values))
            if values[k] - values[1] < 1e-8 * max(values[-1], 1.0)
        ]
        vector = vectors[:, degenerate] @ (
            1.0 / np.sqrt(np.arange(len(degenerate)) + 1)
        )
        local = np.argsort(np.round(vector, 10), kind="stable")
        if local[0] > local[-1]:
            local = local[::-1]
        result.extend(component[k] for k in local)
    return result


def _move_sites(weights: np.ndarray, order: np.ndarray, sweeps: int = 20) -> np.ndarray:
    """Move one site at a time to the position that decreases the cost the most."""
    degree = weights.sum(axis=1)
    cuts = _cuts(weights, order)
    for _ in range(sweeps):
        changed = False
        for site in order.copy():
            pos = int(np.flatnonzero(order == site)[0])
            # inside[k]: weight between ``site`` and the positions 0..k
            inside = np.cumsum(weights[site, order])
            squared = cuts**2
            # Moving to the right, to the positions pos+1, ..., n-1
            right = cuts[pos + 1 :] - degree[site] + 2 * inside[pos + 1 : -1]
            right = np.append(right, inside[-1] * 2 - degree[site])
            right = right[: len(cuts) - pos]
            delta_right = np.cumsum(right**2 - squared[pos:])
            # Moving to the left, to the positions 0, ..., pos-1
            left = (
                np.concatenate([[0.0], cuts])[:pos]
                + degree[site]
                - 2 * np.concatenate([[0.0], inside])[:pos]
            )
            delta_left = np.cumsum((left**2 - squared[:pos])[::-1])[::-1]
            delta = np.concatenate([delta_left, [0.0], delta_right])
            target = int(np.argmin(delta))
            if delta[target] < -1e-10 * max(float(squared.sum()), 1e-300):
                rest = np.delete(order, pos)
                order = np.insert(rest, target, site)
                cuts = _cuts(weights, order)
                changed = True
        if not changed:
            break
    return order


def optimal_order(
    weights: np.ndarray, candidates: Sequence[Sequence[int]] = ()
) -> List[int]:
    """Order of the sites with a small cost, for the interaction ``weights``.

    Parameters
    ----------
    weights : numpy.ndarray
        Symmetric matrix of non-negative weights, with zeros in the diagonal.
    candidates : sequence of orders, optional
        Orders that are also used as starting points. In case of a tie, the
        first one is preferred. Default: the order of the matrix.

    Returns
    -------
    list of int
        The sites in their order along the chain. Its cost is never larger
        than the cost of the candidates.
    """
    size = len(weights)
    starts = [list(order) for order in candidates] or [list(range(size))]
    if size < 3:
        return starts[0]
    best = None
    best_cost = np.inf
    for start in itertools.chain(starts, [_fiedler_order(weights)]):
        for order in (np.asarray(start), _move_sites(weights, np.asarray(start))):
            cost = order_cost(weights, order.tolist())
            if best is None or cost < best_cost * (1 - 1e-10):
                best, best_cost = order, cost
    assert best is not None
    return [int(site) for site in best]


def graph_weights(nodes: Sequence[str], edges: Iterable[Tuple[str, str]]) -> np.ndarray:
    """Interaction weights of a graph: the number of bonds between each pair."""
    position = {node: pos for pos, node in enumerate(nodes)}
    weights = np.zeros((len(nodes), len(nodes)))
    for source, target in edges:
        i, j = position[source], position[target]
        if i != j:
            weights[i, j] += 1
            weights[j, i] += 1
    return weights


def term_weights(size: int, terms: Iterable) -> np.ndarray:
    """Interaction weights of the terms of :func:`~qalma.mps.gs_operator.hamiltonian_terms`.

    Each pair of sites of a term gets the norm of the term. In the products of
    one-site operators, only the sites whose factor is not diagonal are
    counted if there are at least two of them: in this way the Jordan-Wigner
    strings do not count as interactions.
    """
    weights = np.zeros((size, size))
    for positions, operator in terms:
        if len(positions) < 2:
            continue
        if isinstance(operator, (list, tuple)):
            factors = [np.asarray(factor) for factor in operator]
            ends = [
                pos
                for pos, factor in zip(positions, factors)
                if np.abs(factor - np.diag(np.diag(factor))).max() > 1e-12
            ]
            if len(ends) < 2:
                ends = [
                    pos
                    for pos, factor in zip(positions, factors)
                    if np.abs(factor - factor[0, 0] * np.eye(len(factor))).max() > 1e-12
                ]
            weight = float(np.prod([np.linalg.norm(f, 2) for f in factors]))
        else:
            ends = list(positions)
            weight = float(np.linalg.norm(np.asarray(operator), 2))
        for i, j in itertools.combinations(ends, 2):
            weights[i, j] += weight
            weights[j, i] += weight
    return weights
