"""Utility functions for visualization.

These functions need `matplotlib`, which is an optional dependency
(``pip install qalma[plot]``). It is imported only when they are called.
"""

from typing import TYPE_CHECKING, Tuple

import numpy as np

__all__ = [
    "draw_ellipse_around_points",
    "draw_operator",
]

if TYPE_CHECKING:
    from matplotlib.axes import Axes as _PLTAxes

    from qalma.operators import Operator


def _import_patches():
    """Import `matplotlib.patches`, with a helpful error if it is missing."""
    try:
        from matplotlib import patches
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "matplotlib is required for the visualization functions. "
            "Install it with `pip install qalma[plot]`."
        ) from exc
    return patches


def draw_ellipse_around_points(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    ax: "_PLTAxes",
    b_ratio: float = 0.15,
) -> None:
    """Draw an ellipse around two points.

    Draw over ``ax`` a semi-transparent ellipse centered at the middle point
    between ``p1`` and ``p2``, with its major axis along the line that joins
    them. The major axis is 1.5 times the distance between the points, so both
    points are inside the ellipse.

    Parameters
    ----------
    p1, p2: Tuple[float, float]
        The ``(x, y)`` coordinates of the points.
    ax: matplotlib.axes.Axes
        The axis over which the ellipse is drawn.
    b_ratio: float, optional
        Controls the width of the ellipse: the minor axis is ``0.7 * b_ratio``
        times the major axis. By default, ``0.15``.

    """
    # Compute center
    x1, y1 = p1
    x2, y2 = p2
    xc, yc = (x1 + x2) / 2, (y1 + y2) / 2

    # Compute major axis length (2a) and angle
    dx, dy = x2 - x1, y2 - y1
    a = np.hypot(dx, dy) / 2
    angle = np.degrees(np.arctan2(dy, dx))  # degrees for matplotlib

    # Minor axis length
    b = a * b_ratio

    # Plotting
    ellipse = _import_patches().Ellipse(
        (xc, yc),
        width=3 * a,
        height=2.1 * b,
        angle=angle,
        edgecolor=(0, 0, 1, 0.2),
        facecolor=(0, 0.3, 1, 0.2),
        lw=2,
    )

    ax.add_patch(ellipse)


def draw_operator(operator: "Operator", axis: "_PLTAxes") -> "_PLTAxes":
    """Draw ``operator`` over the axis.

    The operator is drawn over the graph of its system, using the coordinates
    of the nodes (see :meth:`~qalma.geometry.GraphDescriptor.complete_coordinates`).
    Each term is drawn according to the number of sites over which it acts:

    * one site: a disk centered at the site.
    * two sites: an ellipse around both sites
      (:func:`~qalma.utils.draw_ellipse_around_points`).
    * three or more sites: a closed red line through the sites.

    Operators that do not act on any site, like scalars, are not drawn. Graphs
    of dimension one are drawn along the horizontal axis.

    This function needs `matplotlib`, which is an optional dependency
    (``pip install qalma[plot]``).

    Parameters
    ----------
    operator: Operator
        The operator to be drawn. It is flattened, and each term of a sum
        operator is drawn separately.
    axis: matplotlib.axes.Axes
        The axis over which the operator is going to be drawn.

    Returns
    -------
    matplotlib.axes.Axes
        The axis over which the operator was drawn.

    Notes
    -----
    The coordinates of the nodes of the graph of the system are completed, if
    they were not defined, and stored in the graph. Three-dimensional graphs are
    not supported.

    Examples
    --------
    >>> from matplotlib.figure import Figure
    >>> from qalma.model import build_spin_chain
    >>> axis = Figure().add_subplot()
    >>> system = build_spin_chain(4)
    >>> op = system.site_operator("Sx", "1[0]") * system.site_operator("Sx", "1[1]")
    >>> axis = draw_operator(op, axis)

    """
    # TODO: handle 3D graphs
    from qalma.operators import SumOperator

    system = operator.system
    g = system.spec["graph"]
    g.complete_coordinates()
    operator = operator.flat()
    if isinstance(operator, SumOperator):
        for term in operator.terms:
            draw_operator(term, axis)
        return axis
    acts_over = operator.acts_over()
    if acts_over:
        # With the qubit representation, sites are qubits of the graph nodes.
        qubit_parent = getattr(system, "qubit_parent", {})
        nodes = {qubit_parent.get(site, site) for site in acts_over}
        coords = [g.nodes[node]["coords"] for node in nodes]
        coords = [(x[0], 0) if len(x) == 1 else x for x in coords]
        if len(coords) == 1:
            axis.add_artist(_import_patches().Circle(coords[0], 0.1))
        elif len(coords) == 2:
            draw_ellipse_around_points(coords[0], coords[1], axis)
        else:
            axis.plot(
                [x[0] for x in coords] + [coords[0][0]],
                [x[1] for x in coords] + [coords[0][1]],
                lw="5",
                c="red",
            )
    return axis
