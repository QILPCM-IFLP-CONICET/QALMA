#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Created on Tue Sep 12 19:07:05 2023.

@author: mauricio
"""

import importlib as _importlib
import logging as _logging

from . import (
    correlations,
    evolution,
    geometry,
    io,
    meanfield,
    model,
    operators,
    projections,
    scalarprod,
    utils,
)
from .alpsmodels import ModelDescriptor, list_models_in_alps_xml, model_from_alps_xml
from .geometry import GraphDescriptor, graph_from_alps_xml, list_geometries_in_alps_xml
from .model import (
    FermionicSignWarning,
    SystemDescriptor,
    build_spin_chain,
    build_system,
    build_system_from_dims,
)
from .version import __version__

# Library logging: QALMA never configures handlers or levels. Messages go to
# the "qalma" logger hierarchy and are silent below WARNING unless the
# application configures logging (e.g. ``logging.basicConfig(level="INFO")``
# or ``logging.getLogger("qalma").setLevel("DEBUG")``).
_logging.getLogger(__name__).addHandler(_logging.NullHandler())

# Subpackages that are loaded when they are first used: they are not needed
# by most calculations, and ``import qalma`` is dominated by QuTiP.
_LAZY_SUBPACKAGES = ("gaussian", "mps")


def __getattr__(name):
    """Import the optional subpackages on first access (``qalma.mps``)."""
    if name in _LAZY_SUBPACKAGES:
        return _importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_LAZY_SUBPACKAGES))


__all__ = [
    "FermionicSignWarning",
    "GraphDescriptor",
    "ModelDescriptor",
    "SystemDescriptor",
    "__version__",
    # Top-level factories
    "build_spin_chain",
    "build_system",
    "build_system_from_dims",
    # Geometry / model
    "geometry",
    "graph_from_alps_xml",
    "list_geometries_in_alps_xml",
    "list_models_in_alps_xml",
    "model",
    "model_from_alps_xml",
    # Core subpackages
    "correlations",
    "evolution",
    "gaussian",
    "io",
    "meanfield",
    "mps",
    "operators",
    "projections",
    "scalarprod",
    # Utilities
    "utils",
]
