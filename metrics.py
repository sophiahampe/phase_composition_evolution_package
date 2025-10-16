"""
metrics.py

Fitness metrics for comparing simulated compositions to target patterns.

Currently provides:
    - geometric_mean_fitness : Evaluates match between simulated and target
      compositions using a geometric mean approach across constrained components.

This metric handles NaN entries in the target matrix as "don't care" positions
and returns a score in [0, 1], where 1.0 represents a perfect match.
"""

import numpy as np

def geometric_mean_fitness(simulated_matrix, target_matrix, epsilon=1e-12):
    """
    Compute the geometric mean match score between simulated and target matrices.

    For each target phase pattern, finds the simulated phase with the highest
    geometric mean over matching/non-matching components, ignoring NaNs.

    Parameters
    ----------
    simulated_matrix : np.ndarray
        Simulated absolute composition (n_phases_sim x n_components).
    target_matrix : np.ndarray
        Target composition pattern (n_target_phases x n_components).
    epsilon : float
        Minimum value before log to avoid -inf.

    Returns
    -------
    float
        Fitness score in [0, 1].
    """
    S = np.asarray(simulated_matrix, dtype=float)
    T = np.asarray(target_matrix, dtype=float)
    if S.ndim != 2 or T.ndim != 2 or S.shape[1] != T.shape[1]:
        raise ValueError("Shape mismatch: simulated (P x C) and target (R x C) must share n_components.")

    n_phases, n_components = S.shape
    n_rows = T.shape[0]

    row_scores = []
    for r in range(n_rows):
        t_row = T[r]
        valid = ~np.isnan(t_row)
        if not np.any(valid):
            # No constraints in this row; skip it
            continue

        idx1 = valid & (t_row == 1)
        idx0 = valid & (t_row == 0)

        best = 0.0
        for p in range(n_phases):
            parts = []
            if np.any(idx1):
                parts.append(S[p, idx1])
            if np.any(idx0):
                parts.append(1.0 - S[p, idx0])

            if not parts:
                # No constraints in this row (shouldn't happen given valid check)
                continue

            vals = np.concatenate(parts)
            vals = np.clip(vals, epsilon, 1.0)
            g = float(np.exp(np.mean(np.log(vals))))
            if g > best:
                best = g

        row_scores.append(best)

    if len(row_scores) == 0:
        return 0.0
    return float(np.mean(row_scores))