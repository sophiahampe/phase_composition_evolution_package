"""
simulator.py

Interface between evolved interaction matrices and the Flory-Huggins solver.

This module defines utilities for running the Flory-Huggins phase finder
(`simulate_absolute_matrix`) and extracting phase volumes from solver
cluster objects (`_extract_volumes`).

It takes interaction matrices (`chis`) and overall component means (`phi_means`),
runs the solver via a provided `flory_class`, and returns an absolute
composition matrix suitable for fitness evaluation.

Key functions:
    - _extract_volumes          : Robust extraction of phase volumes from solver output.
    - simulate_absolute_matrix  : Run solver and compute absolute composition matrix.
"""

import numpy as np

# This module assumes you have `flory` installed and available.

def _extract_volumes(clusters, n_phases):
    """
    Attempt to extract phase volumes from a clusters object.

    The function tries several common attribute names on the `clusters`
    object: "volumes", "volume", "weights", "fractions_phase".
    It ensures the result has shape `(n_phases,)`. If extraction fails,
    equal volumes are returned.

    Parameters
    ----------
    clusters : object
        Clusters object from Flory-Huggins solver output.
    n_phases : int
        Expected number of phases.

    Returns
    -------
    np.ndarray
        1D array of length `n_phases` with phase volumes (sums to 1).
    """
    # Try common attribute names
    for attr in ("volumes", "volume", "weights", "fractions_phase"):
        v = getattr(clusters, attr, None)
        if v is not None:
            v = np.asarray(v, dtype=float).reshape(-1)
            if v.size == n_phases:
                return v
    # Fallback: equal volumes
    return np.ones(n_phases, dtype=float) / max(1, n_phases)

def simulate_absolute_matrix(num_comp, chis, phi_means, flory_class, compute_abs_matrix):
    """
    Run the Flory-Huggins phase solver and compute absolute composition matrix.

    The solver attempts to find coexisting phases for a given set of
    interaction parameters (`chis`) and overall composition (`phi_means`)
    using the provided `flory_class` model.

    Parameters
    ----------
    num_comp : int
        Number of components in the mixture.
    chis : np.ndarray
        Symmetric (num_comp x num_comp) interaction matrix.
    phi_means : np.ndarray
        Overall composition per component (length = num_comp, sums to 1).
    flory_class : class
        Class implementing Flory-Huggins interaction and entropy model.
    compute_abs_matrix : callable
        Function to compute absolute phase composition matrix from
        (fractions, volumes, phi_means).

    Returns
    -------
    tuple
        abs_matrix : np.ndarray or None
            Absolute composition matrix (n_phases x num_comp), or None if solver fails.
        maxsteps_reached_flag : bool
            True if solver stopped due to reaching max_steps or non-convergence.
    """
    import flory  # imported locally to avoid hard dependency at import time

    phases = flory_class(num_comp, chis)
    ensemble = flory.CanonicalEnsemble(num_comp, phi_means)

    # Set our solver limit here so we can check later
    max_steps = 1000000
    finder = flory.CoexistingPhasesFinder(
        phases.interaction,
        phases.entropy,
        ensemble,
        progress=None,
        max_steps=max_steps,
        tolerance=1e-04,
        compiled_kwargs={"additional_chis_shift": 2.0}  # your desired shift
    )

    result = finder.run(progress=None)

    # --- Detect if stopped because of hitting max_steps ---
    maxsteps_reached = False
    if hasattr(result, "n_steps") and getattr(result, "n_steps") >= max_steps:
        maxsteps_reached = True
    elif hasattr(result, "iterations") and getattr(result, "iterations") >= max_steps:
        maxsteps_reached = True
    elif hasattr(result, "converged") and getattr(result, "converged") is False:
        # Some flory versions don't have n_steps/iterations, but have a convergence flag
        maxsteps_reached = True

    clusters = result.get_clusters().sort().normalize()
    fractions = clusters.fractions  # (n_phases, num_comp)
    if fractions is None:
        return None, maxsteps_reached

    n_phases = fractions.shape[0]
    volumes = _extract_volumes(clusters, n_phases)
    abs_matrix = compute_abs_matrix(fractions, volumes, phi_means)
    return abs_matrix, maxsteps_reached