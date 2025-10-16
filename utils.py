"""
utils.py

General utility functions for the phase composition evolution package.

Defines:
    - set_seed : Create a NumPy random generator, optionally seeded.

These helpers are used across different modules for consistent
random number generation and reproducibility.
"""

import numpy as np

def set_seed(seed=None):
    """
    Create a NumPy random generator, optionally seeded.

    Parameters
    ----------
    seed : int or None
        Integer seed for reproducibility. If None, use global RNG.

    Returns
    -------
    numpy.random.Generator or module
        RNG instance if seed given, else numpy.random module.
    """
    if seed is None:
        return np.random
    return np.random.default_rng(seed)