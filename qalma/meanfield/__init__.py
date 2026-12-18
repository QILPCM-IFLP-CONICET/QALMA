"""Meanfield module.

This module include functions used for implement different flavors of
the meanfield approximation.
"""

from .meanfield import project_meanfield
from .mfa import variational_mfa
from .self_consistent_projections import self_consistent_project_meanfield
from .spa import SPABreakdownWarning, SPAResult, SPASamples, UniformSPAModel
from .spa_lattice import LatticeSPAModel
from .symmetry_breaking import symmetry_breaking_mfa
from .variational import (
    compute_free_energy,
    compute_t_score,
    compute_variance,
    variational_quadratic_mfa,
)

__all__ = [
    "LatticeSPAModel",
    "SPABreakdownWarning",
    "SPAResult",
    "SPASamples",
    "UniformSPAModel",
    "compute_t_score",
    "compute_free_energy",
    "compute_variance",
    "symmetry_breaking_mfa",
    "project_meanfield",
    "self_consistent_project_meanfield",
    "variational_mfa",
    "variational_quadratic_mfa",
]
