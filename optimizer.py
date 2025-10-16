"""
optimizer.py

Serial (single-process) implementation of the evolutionary algorithm and core GA utilities.

This module provides:
    - evolve_interactions     : Serial genetic algorithm main entry point.
    - _evaluate_individual    : Simulation + fitness evaluation for a single candidate.
    - random_interaction_matrix: Generate random symmetric χ-matrices.
    - mutate_matrix           : Apply Gaussian noise mutation to χ-matrices.
    - phase_count_fitness     : Fitness component for matching target number of phases.
    - roulette_select         : Selection operator using roulette-wheel probabilities.
    - _pad_abs_matrix         : Pad/truncate composition matrices to expected dimensions.

The serial mode is simpler than the parallel one in `parallel.py` and useful for
small populations or environments without multiprocessing support.
"""

import numpy as np
import os
import time
import concurrent.futures
from .metrics import geometric_mean_fitness
from .simulator import simulate_absolute_matrix
from .composition import compute_absolute_matrix

# =========================================================
# Core evaluation helper
# =========================================================
def _evaluate_individual(args):
    """
    Evaluate a single candidate interaction matrix for fitness.

    Runs the Flory-Huggins solver, computes absolute compositions,
    compares to target, and returns composite fitness.

    Parameters
    ----------
    args : tuple
        (chis, num_comp, phi_means, flory_class,
         weight_phase_count, target_phase_count, target_matrix,
         verbose, solver_timeout) — see evolve_interactions for meaning.

    Returns
    -------
    tuple
        (total_fitness, comp_fitness, phase_fitness, abs_matrix,
         wallclock_timeout_flag, maxsteps_timeout_flag)
    """
    (chis, num_comp, phi_means, flory_class,
     weight_phase_count, target_phase_count, target_matrix,
     verbose, solver_timeout) = args

    pid = os.getpid()
    timed_out_wall = False
    timed_out_maxsteps = False

    def solver_job():
        return simulate_absolute_matrix(
            num_comp, chis, phi_means, flory_class, compute_absolute_matrix
        )

    try:
        if solver_timeout is not None:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(solver_job)
                try:
                    abs_mat, maxsteps_flag = future.result(timeout=solver_timeout)
                except concurrent.futures.TimeoutError:
                    timed_out_wall = True
                    if verbose:
                        print(f"[Worker {pid}] Solver wall-clock timeout after {solver_timeout}s — assigning low fitness", flush=True)
                    bad = 1e-9
                    return bad, bad, bad, None, timed_out_wall, timed_out_maxsteps
        else:
            abs_mat, maxsteps_flag = solver_job()

        if maxsteps_flag:
            timed_out_maxsteps = True
            if verbose:
                print(f"[Worker {pid}] Solver hit max_steps limit — assigning low fitness", flush=True)
            bad = 1e-9
            return bad, bad, bad, None, timed_out_wall, timed_out_maxsteps

        if abs_mat is None:
            bad = 1e-9
            return bad, bad, bad, None, timed_out_wall, timed_out_maxsteps

        f_comp = geometric_mean_fitness(abs_mat, target_matrix)
        f_phase = phase_count_fitness(abs_mat.shape[0], target_phase_count) if weight_phase_count > 0 else 0.0
        total = (1.0 - weight_phase_count) * f_comp + weight_phase_count * f_phase
        return total, f_comp, f_phase, abs_mat, timed_out_wall, timed_out_maxsteps

    except Exception as e:
        if verbose:
            print(f"[WARN] Simulation failed: {e}")
        bad = 1e-9
        return bad, bad, bad, None, timed_out_wall, timed_out_maxsteps

# =========================================================
# Utility functions
# =========================================================
def random_interaction_matrix(num_comp, chi_mean=None, chi_std=1.0, rng=None):
    """
    Generate a symmetric random interaction matrix.

    Off-diagonal elements are drawn from N(chi_mean, chi_std).
    Diagonal elements are zero.

    Parameters
    ----------
    num_comp : int
        Number of components.
    chi_mean : float or None
        Mean of distribution. Defaults to 3 + 0.4*num_comp.
    chi_std : float
        Standard deviation.
    rng : numpy.random.Generator or RandomState
        RNG instance.

    Returns
    -------
    np.ndarray
        Interaction matrix (num_comp x num_comp).
    """
    if chi_mean is None:
        chi_mean = 3 + 0.4 * num_comp
    if rng is None:
        rng = np.random
    chis = np.zeros((num_comp, num_comp), dtype=float)
    idx = np.triu_indices(num_comp, 1)
    vals = rng.normal(chi_mean, chi_std, size=idx[0].size)
    chis[idx] = vals
    chis[(idx[1], idx[0])] = vals
    return chis

def mutate_matrix(chis, mutation_size=0.1, rng=None, norm_max=np.inf):
    """
    Apply Gaussian mutation noise to a symmetric interaction matrix.

    The off-diagonal elements are perturbed by random values drawn from
    N(0, mutation_size). Symmetry is preserved by mirroring the upper triangle.

    If `norm_max` is finite, the mean absolute value of off-diagonal elements
    is scaled down proportionally if it exceeds `norm_max`.

    Parameters
    ----------
    chis : np.ndarray
        Symmetric (num_comp x num_comp) interaction matrix to mutate.
    mutation_size : float, optional
        Standard deviation of Gaussian noise added to each off-diagonal element.
    rng : numpy.random.Generator or numpy.random.RandomState, optional
        Random number generator to use. Defaults to `numpy.random`.
    norm_max : float, optional
        Maximum allowed mean absolute value of off-diagonal `chis` entries.
        If exceeded, the entire matrix is scaled to meet this maximum.
        Defaults to np.inf (no scaling).

    Returns
    -------
    None
        The mutation is performed in place on `chis`.
    """
    if rng is None:
        rng = np.random
    n = chis.shape[0]
    delta = np.zeros_like(chis)
    idx = np.triu_indices(n, 1)
    delta_vals = rng.normal(0, mutation_size, size=idx[0].size)
    delta[idx] = delta_vals
    delta[(idx[1], idx[0])] = delta_vals
    chis += delta
    if np.isfinite(norm_max):
        mean_abs = np.mean(np.abs(chis[idx]))
        if mean_abs > norm_max and mean_abs > 0:
            chis *= (norm_max / mean_abs)

def phase_count_fitness(n_phases, target_phase_count, tolerance=0.5):
    """
    Compute a Gaussian fitness based on deviation from target phase count.

    The fitness is highest when `n_phases` equals `target_phase_count` and
    decreases as the difference grows, following an exp(-0.5 * arg^2) curve.

    Parameters
    ----------
    n_phases : int
        Number of phases observed/simulated.
    target_phase_count : int
        Desired number of phases.
    tolerance : float, optional
        Width parameter of the Gaussian penalty. Smaller values give
        stricter penalties for deviations.

    Returns
    -------
    float
        Fitness contribution in the range (0, 1].
    """
    arg = (n_phases - target_phase_count) / tolerance
    return float(np.exp(-0.5 * arg * arg))

def roulette_select(population, fitnesses, rng=None):
    """
    Select individuals from a population using roulette-wheel selection.

    Each individual is chosen with probability proportional to its fitness.
    The selection is with replacement, and returns a new list of candidates.

    Parameters
    ----------
    population : list of np.ndarray
        List of candidate interaction matrices or individuals.
    fitnesses : list or np.ndarray of float
        Corresponding fitness values for each individual.
    rng : numpy.random.Generator or numpy.random.RandomState, optional
        Random number generator to use. Defaults to `numpy.random`.

    Returns
    -------
    list
        New list of selected individuals (copies) of same length as `population`.
    """
    if rng is None:
        rng = np.random
    f = np.asarray(fitnesses, dtype=float)
    minf = f.min()
    if minf < 0:
        f = f - minf
    probs = f + 1e-12
    probs = probs / probs.sum()
    idx = rng.choice(len(population), size=len(population), replace=True, p=probs)
    return [population[i].copy() for i in idx]

def _pad_abs_matrix(matrix, num_comp):
    """
    Pad or truncate an absolute composition matrix to have `num_comp` rows.

    If `matrix` is None or its number of rows exceeds `num_comp`, a zero
    matrix of shape `(num_comp, num_comp)` is returned. Otherwise, extra
    rows are appended as zeros until the desired row count is reached.

    Parameters
    ----------
    matrix : np.ndarray or None
        Absolute composition matrix (n_phases x num_comp).
    num_comp : int
        Number of components.

    Returns
    -------
    np.ndarray
        Padded or truncated composition matrix of shape `(num_comp, num_comp)`.
    """
    if matrix is None:
        return np.zeros((num_comp, num_comp))
    if matrix.shape[0] > num_comp:
        return np.zeros((num_comp, num_comp))
    pad_rows = num_comp - matrix.shape[0]
    if pad_rows > 0:
        matrix = np.vstack([matrix, np.zeros((pad_rows, num_comp))])
    return matrix

# =========================================================
# Serial EA with solver_timeout + separate timeout logging
# =========================================================
def evolve_interactions(
    num_comp,
    target_phase_count,
    target_matrix,
    phi_means,
    flory_class,
    pop_size=16,
    n_generations=30,
    mutation_size=0.1,
    chi_mean=3.0,
    chi_std=3.0,
    weight_phase_count=0.0,
    selection="roulette",
    rng_init=None,
    rng_mut=None,
    rng_sel=None,
    verbose=True,
    solver_timeout=None
):
    """
    Run a serial (single‑process) genetic algorithm to evolve 
    Flory-Huggins interaction matrices.

    This version evaluates all individuals sequentially each generation.
    Fitness is computed using `geometric_mean_fitness` for the absolute
    composition match, plus optional `phase_count_fitness` weighting.

    Parameters
    ----------
    num_comp : int
        Number of components in the system.
    target_phase_count : int
        Desired number of phases in final solution.
    target_matrix : np.ndarray, shape (n_target_phases, num_comp)
        Target absolute composition matrix (rows = phases, cols = components).
        NaNs in target indicate unconstrained components.
    phi_means : np.ndarray, shape (num_comp,)
        Overall mean composition of each component; sums to ~1.
    flory_class : type
        Class or factory for creating a Flory-Huggins model.
    pop_size : int, optional
        Population size (default 16 for serial mode).
    n_generations : int, optional
        Number of generations to run. Default is 30.
    mutation_size : float, optional
        Std. deviation for Gaussian mutation noise in `mutate_matrix`.
    chi_mean : float, optional
        Mean χ value for initial population (off-diagonals).
    chi_std : float, optional
        Std. deviation for initial χ (off-diagonals).
    weight_phase_count : float, optional
        Relative weight of phase-count fitness vs. composition. Default is 0.0.
    selection : {"roulette"}, optional
        Selection method. Only "roulette" is supported.
    rng_init, rng_mut, rng_sel : numpy.random.Generator or RandomState, optional
        RNG instances for initialization, mutation, and selection. Defaults to `numpy.random`.
    verbose : bool, optional
        Print information about fitness and timeouts each generation.
    solver_timeout : float or None, optional
        Wall-clock timeout for solver run in seconds. If exceeded,
        individual's fitness is set very low.

    Returns
    -------
    tuple
        log : list of dict
            Data per generation (fitness arrays, best solution, compositions, etc.).
        population : list
            Final generation population (list of χ-matrices).
        history_abs : list
            List of absolute composition matrices per generation.
        total_timeouts_run : int
            Total number of solver timeouts (wall-clock or max-steps).

    Notes
    -----
    - Uses `_evaluate_individual` for scoring.  
    - Stores and prints detailed progress including timeout counts.
    - Selection step is applied after mutation and evaluation each generation.
    """
    if rng_init is None: rng_init = np.random
    if rng_mut is None: rng_mut = np.random
    if rng_sel is None: rng_sel = np.random

    population = [random_interaction_matrix(num_comp, chi_mean=chi_mean, chi_std=chi_std, rng=rng_init)
                  for _ in range(pop_size)]

    total_timeouts_run = 0

    # Generation 0 evaluation
    args_iter = [
        (chis, num_comp, phi_means, flory_class,
         weight_phase_count, target_phase_count, target_matrix, verbose, solver_timeout)
        for chis in population
    ]
    fitness, comp_fit, phase_fit, abs_mats, wall_flags, maxstep_flags = zip(*map(_evaluate_individual, args_iter))
    wall_count = sum(wall_flags)
    maxstep_count = sum(maxstep_flags)
    timeout_count = wall_count + maxstep_count
    total_timeouts_run += timeout_count
    if verbose:
        print(f"[Gen 0] Timed-out: {timeout_count} (wall: {wall_count}, max_steps: {maxstep_count}) / {len(population)}", flush=True)

    fitness, comp_fit, phase_fit, abs_mats = list(fitness), list(comp_fit), list(phase_fit), list(abs_mats)

    # Store generation 0
    log = [{
        "gen": 0,
        "fitness": np.array(fitness, dtype=float),
        "comp_fitness": np.array(comp_fit, dtype=float),
        "phase_fitness": np.array(phase_fit, dtype=float),
        "best_idx": int(np.argmax(fitness)),
        "best_chis": population[int(np.argmax(fitness))].copy(),
        "chis_all": np.stack([ind.copy() for ind in population]),
        "compositions_all": np.stack([_pad_abs_matrix(abs_mats[i], num_comp) for i in range(len(abs_mats))])
    }]

    history_abs = [abs_mats]

    import time as _time; t_start = _time.time()

    # Evolution loop
    for gen in range(1, n_generations + 1):
        for chis in population:
            mutate_matrix(chis, mutation_size=mutation_size, rng=rng_mut)

        args_iter = [
            (chis, num_comp, phi_means, flory_class,
             weight_phase_count, target_phase_count, target_matrix, verbose, solver_timeout)
            for chis in population
        ]
        fitness, comp_fit, phase_fit, abs_mats, wall_flags, maxstep_flags = zip(*map(_evaluate_individual, args_iter))
        wall_count = sum(wall_flags)
        maxstep_count = sum(maxstep_flags)
        timeout_count = wall_count + maxstep_count
        total_timeouts_run += timeout_count
        if verbose:
            print(f"[Gen {gen}] Timed-out: {timeout_count} (wall: {wall_count}, max_steps: {maxstep_count}) / {len(population)}", flush=True)

        fitness, comp_fit, phase_fit, abs_mats = list(fitness), list(comp_fit), list(phase_fit), list(abs_mats)
        history_abs.append(abs_mats)

        if selection == "roulette":
            population = roulette_select(population, fitness, rng=rng_sel)
        else:
            raise ValueError("Only 'roulette' selection is implemented.")

        log.append({
            "gen": gen,
            "fitness": np.array(fitness, dtype=float),
            "comp_fitness": np.array(comp_fit, dtype=float),
            "phase_fitness": np.array(phase_fit, dtype=float),
            "best_idx": int(np.argmax(fitness)),
            "best_chis": population[int(np.argmax(fitness))].copy(),
            "chis_all": np.stack([ind.copy() for ind in population]),
            "compositions_all": np.stack([_pad_abs_matrix(abs_mats[i], num_comp) for i in range(len(abs_mats))])
        })

        if verbose:
            elapsed = _time.time() - t_start
            pct_done = (gen / n_generations) * 100
            gens_left = n_generations - gen
            time_per_gen = elapsed / gen
            eta = gens_left * time_per_gen
            print(f"[Progress] Gen {gen}/{n_generations} "
                  f"({pct_done:.1f}%) | mean/max fitness = {np.mean(fitness):.3f}/{np.max(fitness):.3f} "
                  f"| Elapsed: {elapsed/60:.1f} min | ETA: {eta/60:.1f} min")

    return log, population, history_abs, total_timeouts_run