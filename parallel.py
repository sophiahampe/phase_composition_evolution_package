"""
parallel.py

Parallel implementation of the evolutionary algorithm for interaction matrix optimization.

Provides:
    - evolve_interactions_parallel : Genetic algorithm running across multiple processes.
    - evolve_interactions_auto     : Automatic selection between parallel and serial modes.
    - _worker_init                 : Worker process BLAS/thread limit initializer.
    - _pad_abs_matrix              : Helper to pad/truncate composition matrices.

Parallel mode uses `concurrent.futures.ProcessPoolExecutor` for population evaluation,
with careful management of BLAS/OpenMP threads to avoid CPU oversubscription.

Intended to work with the same API and population evaluation functions as in `optimizer.py`.
"""

import os
import sys
import time
import numpy as np
from concurrent.futures import ProcessPoolExecutor

try:
    from threadpoolctl import threadpool_limits
except ImportError:
    class threadpool_limits:
        def __init__(self, limits=1): pass
        def __enter__(self): pass
        def __exit__(self, *a): pass

from .optimizer import (
    _evaluate_individual,
    random_interaction_matrix,
    mutate_matrix,
    roulette_select,
    evolve_interactions as evolve_serial
)

def _pad_abs_matrix(matrix, num_comp):
    """
    Ensure that an absolute composition matrix has exactly `num_comp` rows.

    Pads missing phases with zeros or returns zeros if the input is None
    or has more phases than num_comp.

    Parameters
    ----------
    matrix : np.ndarray or None
        Absolute composition matrix (`n_phases` x `num_comp`).
    num_comp : int
        Number of components.

    Returns
    -------
    np.ndarray
        Padded composition matrix (`num_comp` x `num_comp`).
    """
    if matrix is None:
        return np.zeros((num_comp, num_comp))
    if matrix.shape[0] > num_comp:
        return np.zeros((num_comp, num_comp))
    pad_rows = num_comp - matrix.shape[0]
    if pad_rows > 0:
        matrix = np.vstack([matrix, np.zeros((pad_rows, num_comp))])
    return matrix

def _worker_init(blas_threads=1):
    """
    Initialize worker process BLAS/thread settings to prevent oversubscription.

    Sets environment variables for OpenMP, BLAS, MKL, BLIS, NUMEXPR, NUMBA
    thread counts, then applies threadpoolctl limits if available.

    Parameters
    ----------
    blas_threads : int
        Number of BLAS threads per process.
    """
    os.environ["OMP_NUM_THREADS"] = str(blas_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(blas_threads)
    os.environ["MKL_NUM_THREADS"] = str(blas_threads)
    os.environ["BLIS_NUM_THREADS"] = str(blas_threads)
    os.environ["NUMEXPR_NUM_THREADS"] = str(blas_threads)
    os.environ["NUMBA_NUM_THREADS"] = str(blas_threads)
    try:
        from threadpoolctl import threadpool_limits as _tpl
        _tpl(limits=blas_threads)
    except Exception:
        pass

def evolve_interactions_parallel(
    num_comp,
    target_phase_count,
    target_matrix,
    phi_means,
    flory_class,
    pop_size=64,
    n_generations=5,
    mutation_size=0.1,
    chi_mean=3.0,
    chi_std=3.0,
    weight_phase_count=0.0,
    selection="roulette",
    rng_init=None,
    rng_mut=None,
    rng_sel=None,
    verbose=True,
    n_workers=None,
    blas_threads=1,
    solver_timeout=None
):
    """
    Run a parallel genetic algorithm (GA) to evolve Flory-Huggins interaction matrices.

    This function uses a ProcessPoolExecutor to evaluate candidate interaction
    matrices in parallel across multiple CPU cores. Each individual in the
    population is scored based on similarity of its simulated absolute
    composition matrix to a given target matrix, optionally also taking into
    account the number of phases.

    Parameters
    ----------
    num_comp : int
        Number of components in the mixture/system.
    target_phase_count : int
        Desired number of phases in the solver output.
    target_matrix : np.ndarray, shape (n_target_phases, num_comp)
        Target absolute composition matrix to match. Each row describes a target
        phase composition, columns represent components. May contain NaN values
        indicating "don't care" positions.
    phi_means : np.ndarray, shape (num_comp,)
        Overall mean composition of each component in the mixture. Sums to ~1.
    flory_class : type
        A class or callable that initializes a Flory-Huggins model for the given
        number of components and interaction parameters (`chis` matrix).
    pop_size : int, optional
        Number of candidate solutions (population size) per generation. Default is 64.
    n_generations : int, optional
        Number of evolution generations to run. Default is 5.
    mutation_size : float, optional
        Standard deviation of Gaussian perturbations applied to matrix elements
        during mutation. Default is 0.1.
    chi_mean : float, optional
        Mean of the initial normal distribution for off-diagonal χ elements
        when generating the initial population. Default is 3.0.
    chi_std : float, optional
        Standard deviation of the initial normal distribution for off-diagonal
        χ elements. Default is 3.0.
    weight_phase_count : float, optional
        Weighting factor for phase-count fitness in the total score. The total
        fitness is:
            total = (1 - weight_phase_count) * composition_fitness
                    + weight_phase_count * phase_count_fitness
        Default is 0.0 (phase count ignored).
    selection : {"roulette"}, optional
        Selection method for choosing the next generation's population.
        Only "roulette" selection is implemented. Default is "roulette".
    rng_init : numpy.random.Generator or numpy.random.RandomState, optional
        Random generator for initial population generation. Defaults to `np.random`.
    rng_mut : numpy.random.Generator or numpy.random.RandomState, optional
        Random generator for mutation steps. Defaults to `np.random`.
    rng_sel : numpy.random.Generator or numpy.random.RandomState, optional
        Random generator for selection. Defaults to `np.random`.
    verbose : bool, optional
        If True, print progress and timeout information. Default is True.
    n_workers : int or None, optional
        Number of parallel workers. If None, defaults to CPU core count or NSLOTS
        environment variable. Limited to at most `pop_size`.
    blas_threads : int, optional
        Number of BLAS threads per worker process. Default is 1.
    solver_timeout : float or None, optional
        Maximum wall-clock time in seconds for each solver run. If exceeded,
        that individual's fitness is set to a very low value. Default is None
        (no timeout).

    Returns
    -------
    tuple
        log : list of dict
            A list of generation statistics. Each dict contains:
                - "gen": generation index (int)
                - "fitness": np.ndarray of fitness scores
                - "comp_fitness": np.ndarray of composition-match fitness scores
                - "phase_fitness": np.ndarray of phase-count fitness scores
                - "best_idx": index of best individual in this generation
                - "best_chis": χ-matrix of the best individual
                - "chis_all": stack of all individuals' χ-matrices
                - "compositions_all": stack of all individuals' padded composition matrices
        total_timeouts_run : int
            Total number of individuals across all generations that timed out
            either due to wall-clock limit or hitting the solver max-steps ceiling.

    Notes
    -----
    - Uses `_evaluate_individual` internally to score candidates.
    - A high product of `n_workers * blas_threads` may oversubscribe CPU threads.
    - The parallel mode uses `ProcessPoolExecutor` with the `_worker_init` function
      to set thread limits in worker processes.
    """
    if n_workers is None:
        n_workers = int(os.environ.get("NSLOTS", 0)) or os.cpu_count()
    n_workers = min(n_workers, pop_size)

    if rng_init is None: rng_init = np.random
    if rng_mut is None: rng_mut = np.random
    if rng_sel is None: rng_sel = np.random

    population = [random_interaction_matrix(num_comp, chi_mean=chi_mean, chi_std=chi_std, rng=rng_init)
                  for _ in range(pop_size)]

    def evaluate_population(pop):
        """
        Evaluate a population of candidate χ-matrices in parallel.

        This helper function prepares argument tuples for each candidate
        interaction matrix (`chis`) and uses a `ProcessPoolExecutor` to run
        `_evaluate_individual` in multiple processes. It collects fitness scores,
        timeout information, and absolute composition matrices, and pads any
        composition matrices to the expected component count.

        Parameters
        ----------
        pop : list of np.ndarray
            List of candidate χ-matrices (shape: num_comp x num_comp) to be evaluated
            in the current generation.

        Returns
        -------
        tuple
            fitness : list of float
                Total fitness scores per candidate.
            comp_fit : list of float
                Composition‑matching fitness per candidate.
            phase_fit : list of float
                Phase‑count fitness per candidate.
            abs_mats_padded : list of np.ndarray
                Padded absolute composition matrices for each candidate
                (shape: num_comp x num_comp).
            timeout_count : int
                Total number of candidates that timed out, either due to
                wall‑clock limit or hitting solver max‑step limit.
            wall_count : int
                Number of candidates that hit the wall‑clock timeout.
            maxstep_count : int
                Number of candidates that stopped because solver reached `max_steps`
                or failed to converge.

        Notes
        -----
        - Uses `_worker_init` in each process to set BLAS and thread limits.
        - The `chunksize` for executor.map is set to the maximum of 4 or
        (population size ÷ number of workers).
        - Composition matrices are padded with zeros if they contain fewer
        phases than `num_comp`, or replaced entirely with zeros if they
        contain more phases than `num_comp`.
        """
        args_iter = [
            (chis, num_comp, phi_means, flory_class,
             weight_phase_count, target_phase_count, target_matrix, verbose, solver_timeout)
            for chis in pop
        ]
        chunksize = max(4, len(args_iter) // n_workers)
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init, initargs=(blas_threads,)) as executor:
            results = list(executor.map(_evaluate_individual, args_iter, chunksize=chunksize))

        fitness, comp_fit, phase_fit, abs_mats, wall_flags, maxstep_flags = zip(*results)
        wall_count = sum(wall_flags)
        maxstep_count = sum(maxstep_flags)
        timeout_count = wall_count + maxstep_count
        abs_mats_padded = [_pad_abs_matrix(m, num_comp) for m in abs_mats]
        return list(fitness), list(comp_fit), list(phase_fit), abs_mats_padded, timeout_count, wall_count, maxstep_count

    log = []
    total_timeouts_run = 0
    with threadpool_limits(limits=blas_threads):
        # Gen 0
        fitness, comp_fit, phase_fit, abs_mats, timeout_count, wall_count, maxstep_count = evaluate_population(population)
        total_timeouts_run += timeout_count
        if verbose:
            print(f"[Gen 0] Timed-out: {timeout_count} (wall: {wall_count}, max_steps: {maxstep_count}) / {len(population)}", flush=True)
        log.append({
            "gen": 0,
            "fitness": np.array(fitness, float),
            "comp_fitness": np.array(comp_fit, float),
            "phase_fitness": np.array(phase_fit, float),
            "best_idx": int(np.argmax(fitness)),
            "best_chis": population[int(np.argmax(fitness))].copy(),
            "chis_all": np.stack([ind.copy() for ind in population]),
            "compositions_all": np.stack(abs_mats)
        })

        t_start = time.time()

        for gen in range(1, n_generations + 1):
            for chis in population:
                mutate_matrix(chis, mutation_size=mutation_size, rng=rng_mut)

            fitness, comp_fit, phase_fit, abs_mats, timeout_count, wall_count, maxstep_count = evaluate_population(population)
            total_timeouts_run += timeout_count
            if verbose:
                print(f"[Gen {gen}] Timed-out: {timeout_count} (wall: {wall_count}, max_steps: {maxstep_count}) / {len(population)}", flush=True)

            if selection == "roulette":
                population = roulette_select(population, fitness, rng=rng_sel)
            else:
                raise ValueError("Only 'roulette' selection is implemented.")

            log.append({
                "gen": gen,
                "fitness": np.array(fitness, float),
                "comp_fitness": np.array(comp_fit, float),
                "phase_fitness": np.array(phase_fit, float),
                "best_idx": int(np.argmax(fitness)),
                "best_chis": population[int(np.argmax(fitness))].copy(),
                "chis_all": np.stack([ind.copy() for ind in population]),
                "compositions_all": np.stack(abs_mats)
            })

            if verbose:
                elapsed = time.time() - t_start
                pct_done = (gen / n_generations) * 100
                gens_left = n_generations - gen
                time_per_gen = elapsed / gen
                eta = gens_left * time_per_gen
                print(f"[Progress] Gen {gen}/{n_generations} "
                      f"({pct_done:.1f}%) | mean/max fitness = {np.mean(fitness):.3f}/{np.max(fitness):.3f} "
                      f"| Elapsed: {elapsed/60:.1f} min | ETA: {eta/60:.1f} min")
                sys.stdout.flush()
    return log, total_timeouts_run

# ================== Auto selector ==================
def evolve_interactions_auto(
    num_comp,
    target_phase_count,
    target_matrix,
    phi_means,
    flory_class,
    pop_size=64,
    n_generations=5,
    mutation_size=0.1,
    chi_mean=3.0,
    chi_std=3.0,
    weight_phase_count=0.0,
    selection="roulette",
    rng_init=None,
    rng_mut=None,
    rng_sel=None,
    verbose=True,
    n_workers=None,
    blas_threads=None,
    solver_timeout=None,
    force_serial=False,
    force_parallel=False
):
    """
    Automatically choose between serial and parallel genetic algorithm modes
    for evolving Flory-Huggins interaction matrices.

    This convenience function examines available CPU cores, BLAS thread
    settings, and population size to determine whether to run
    `evolve_interactions_parallel` or `evolve_serial` (from optimizer.py).
    The user may override the decision via `force_serial` or `force_parallel`.

    Parameters
    ----------
    num_comp : int
        Number of components in the mixture/system.
    target_phase_count : int
        Desired number of phases in solver output.
    target_matrix : np.ndarray, shape (n_target_phases, num_comp)
        Target absolute composition matrix to match. Each row describes
        a target phase composition, columns represent components; NaNs
        indicate unconstrained components.
    phi_means : np.ndarray, shape (num_comp,)
        Overall mean composition of each component. Should sum to ~1.
    flory_class : type
        A class or callable that initializes a Flory-Huggins model.
    pop_size : int, optional
        Number of candidates per generation. Default is 64.
    n_generations : int, optional
        Number of generations to evolve. Default is 5.
    mutation_size : float, optional
        Standard deviation of Gaussian mutation noise applied to
        `chis` matrices each iteration. Default is 0.1.
    chi_mean : float, optional
        Mean of initial χ value distribution for off-diagonals.
    chi_std : float, optional
        Standard deviation for initial χ values (off-diagonals).
    weight_phase_count : float, optional
        Relative weight of phase-count fitness vs. composition fitness.
        Default is 0.0 (ignore phase-count).
    selection : {"roulette"}, optional
        Selection method. Only "roulette" supported.
    rng_init, rng_mut, rng_sel : numpy.random.Generator or RandomState, optional
        RNG instances for initialization, mutation, and selection. Defaults
        to `numpy.random` if None.
    verbose : bool, optional
        If True, print decision messages and progress updates.
    n_workers : int or None, optional
        Number of parallel worker processes. Defaults to CPU count or
        environment variable NSLOTS.
    blas_threads : int or None, optional
        Number of BLAS threads per worker in parallel mode.
    solver_timeout : float or None, optional
        Wall-clock timeout for solver runs (seconds) in parallel or serial mode.
    force_serial : bool, optional
        If True, always run in serial mode regardless of detected cores.
    force_parallel : bool, optional
        If True, always run in parallel mode regardless of detected cores.

    Returns
    -------
    Various
        Output of either `evolve_interactions_parallel` or `evolve_serial`, i.e.:
        - If parallel: `(log, total_timeouts_run)`
        - If serial: `(log, final_population, history_abs, total_timeouts_run)`

    Notes
    -----
    - Warns if `blas_threads * n_workers` exceeds available cores
      (possible oversubscription).
    - Decision logic:
        * Parallel mode if detected_cores > 1 AND pop_size >= 2 * detected_cores,
          unless `force_serial` is True.
        * Serial mode if cores are few or forced.
    - The parallel mode prints `[MODE] Using PARALLEL ...` with chosen settings.
      The serial mode prints `[MODE] Using SERIAL evolution`.
    """
    detected_cores = int(os.environ.get("NSLOTS", 0)) or os.cpu_count()
    if force_parallel:
        if blas_threads is None:
            blas_threads = 1
            if verbose:
                print(f"[AUTO] blas_threads not set → defaulting to {blas_threads}")
        if n_workers is None:
            n_workers = detected_cores
            if verbose:
                print(f"[AUTO] n_workers not set → defaulting to all {n_workers} cores")
    if (blas_threads or 0) > 1 and (n_workers or 0) > 1:
        total_threads = blas_threads * n_workers
        print(f"[WARN] blas_threads={blas_threads} with n_workers={n_workers} → "
              f"{total_threads} threads per generation step may cause oversubscription!", flush=True)

    if force_serial:
        run_parallel = False
    elif force_parallel:
        run_parallel = True
    else:
        run_parallel = detected_cores > 1 and pop_size >= 2 * detected_cores

    if run_parallel:
        print(f"[MODE] Using PARALLEL evolution with {n_workers} workers, {blas_threads} threads/worker", flush=True)
        return evolve_interactions_parallel(
            num_comp=num_comp,
            target_phase_count=target_phase_count,
            target_matrix=target_matrix,
            phi_means=phi_means,
            flory_class=flory_class,
            pop_size=pop_size,
            n_generations=n_generations,
            mutation_size=mutation_size,
            chi_mean=chi_mean,
            chi_std=chi_std,
            weight_phase_count=weight_phase_count,
            selection=selection,
            rng_init=rng_init,
            rng_mut=rng_mut,
            rng_sel=rng_sel,
            verbose=verbose,
            n_workers=n_workers,
            blas_threads=blas_threads,
            solver_timeout=solver_timeout
        )
    else:
        print(f"[MODE] Using SERIAL evolution", flush=True)
        return evolve_serial(
            num_comp=num_comp,
            target_phase_count=target_phase_count,
            target_matrix=target_matrix,
            phi_means=phi_means,
            flory_class=flory_class,
            pop_size=pop_size,
            n_generations=n_generations,
            mutation_size=mutation_size,
            chi_mean=chi_mean,
            chi_std=chi_std,
            weight_phase_count=weight_phase_count,
            selection=selection,
            rng_init=rng_init,
            rng_mut=rng_mut,
            rng_sel=rng_sel,
            verbose=verbose,
            solver_timeout=solver_timeout
        )