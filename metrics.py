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
    Compute a geometric-mean-based fitness score between a simulated absolute
    phase–component matrix and a binary/NaN target matrix.

    Level 1 (within-phase geometric mean):
      - For each target row r (describing one desired phase composition pattern):
        * For each simulated phase p in the simulated matrix S:
              vals = concat(
                  S[p, j]      for j where target[r, j] == 1,
                  1 - S[p, j]  for j where target[r, j] == 0
              )
          (NaN entries in the target are "don't care" and ignored)
        * Clip vals into [epsilon, 1] for safety
        * Compute within-phase match score:
              g(p, r) = exp( mean( log(vals) ) )
        * Row score for r = max_p g(p, r)
          (pick the simulated phase that best matches that target row)

    Level 2 (geometric mean across target rows):
      - Let row_scores = [best match score for each target row r]
      - Clip to [epsilon, 1] to avoid log(0)
      - Return geometric mean across row_scores:
            fitness = exp( mean( log(row_scores) ) )

    Why geometric mean across rows?
      - Preserves multiplicative penalty for mismatches
      - Rewards simultaneously high matches across *all* target phases
      - Consistent with geometric aggregation already used within a phase

    Args:
        simulated_matrix : array-like, shape (n_phases_sim, n_components)
            Absolute phase–component distributions from simulation
        target_matrix    : array-like, shape (n_target_rows, n_components)
            Binary/NaN desired phase patterns (NaN = don't care)
        epsilon          : float, safety lower bound to avoid log(0)

    Returns:
        float, overall geometric mean fitness in [0, 1]
    """
    S = np.asarray(simulated_matrix, dtype=float)
    T = np.asarray(target_matrix, dtype=float)
    if S.ndim != 2 or T.ndim != 2 or S.shape[1] != T.shape[1]:
        raise ValueError(
            "Shape mismatch: simulated (P x C) and target (R x C) must share n_components."
        )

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
                continue

            vals = np.concatenate(parts)
            vals = np.clip(vals, epsilon, 1.0)
            g = float(np.exp(np.mean(np.log(vals))))  # geometric mean for phase p
            if g > best:
                best = g

        row_scores.append(best)

    if len(row_scores) == 0:
        return 0.0

    # Geometric mean across row scores for final fitness
    row_scores = np.clip(row_scores, epsilon, 1.0)
    return float(np.exp(np.mean(np.log(row_scores))))
