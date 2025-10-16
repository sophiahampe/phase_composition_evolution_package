"""
phase_composition_evolution_package

Evolutionary optimization framework for Flory-Huggins interaction matrices.

This package implements genetic algorithms to evolve symmetric χ-matrices
such that their simulated equilibrium phase compositions match a given
target matrix. Fitness is computed as a weighted combination of:
    1. Composition-match score (`geometric_mean_fitness`)
    2. Phase-count match score (`phase_count_fitness`, optional)

Modules:
    - simulator     : Wrapper to run Flory-Huggins solver and extract data.
    - optimizer     : Serial evolutionary algorithm implementation.
    - parallel      : Parallel evolutionary algorithm implementation.
    - composition   : Phase fraction -> absolute composition conversion.
    - metrics       : Fitness functions.
    - utils         : General helpers (e.g., RNG seeding).

Main entry points:
    - evolve_interactions          : Serial GA.
    - evolve_interactions_parallel : Parallel GA.
    - evolve_interactions_auto     : Automatic mode selection.
"""

from .optimizer import evolve_interactions
from .parallel import evolve_interactions_parallel, evolve_interactions_auto

__all__ = [
    "evolve_interactions",
    "evolve_interactions_parallel",
    "evolve_interactions_auto"
]