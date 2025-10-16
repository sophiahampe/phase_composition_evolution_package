"""
composition.py

Conversion utilities for phase fractions/volumes into absolute composition matrices.

Defines:
    - compute_absolute_matrix : Computes absolute per-component distribution
      across phases, normalized such that each column sums to 1.

Used by both serial and parallel evolutionary algorithms after running
the Flory-Huggins solver, prior to computing fitness scores.
"""

import numpy as np

def compute_absolute_matrix(fractions, volumes, phi_means, epsilon=1e-12, clip=True, renormalize=True):
    """
    Convert phase fractions and volumes into absolute composition matrix.

    Parameters
    ----------
    fractions : np.ndarray
        Phase compositions (n_phases x n_components), rows sum to 1.
    volumes : np.ndarray
        Phase volumes (length n_phases), sum to ~1.
    phi_means : np.ndarray
        Overall composition per component, sum to ~1.
    epsilon : float
        Safety factor to avoid division by zero.
    clip : bool
        If True, clip results to [0, 1].
    renormalize : bool
        If True, normalize columns to sum to 1.

    Returns
    -------
    np.ndarray
        Absolute composition matrix (n_phases x n_components), columns sum to 1.
    """
    fractions = np.asarray(fractions, dtype=float)
    volumes = np.asarray(volumes, dtype=float)
    phi_means = np.asarray(phi_means, dtype=float)

    # Normalize volumes and phi_means for safety
    v_sum = volumes.sum()
    if v_sum <= 0:
        raise ValueError("Volumes must sum to a positive value.")
    volumes = volumes / v_sum

    pm_sum = phi_means.sum()
    if pm_sum <= 0:
        raise ValueError("phi_means must sum to a positive value.")
    phi_means = phi_means / pm_sum

    A = volumes[:, None] * fractions
    abs_matrix = A / (phi_means[None, :] + epsilon)

    if clip:
        abs_matrix = np.clip(abs_matrix, 0.0, 1.0)

    if renormalize:
        col_sums = abs_matrix.sum(axis=0, keepdims=True) + epsilon
        abs_matrix = abs_matrix / col_sums

    return abs_matrix