# Phase Composition Evolution Package

Evolutionary optimization framework for **Flory-Huggins** interaction matrices.

This package implements genetic algorithms to evolve symmetric χ-matrices
so that their simulated equilibrium phase compositions match a specified **target composition matrix**.

Fitness is computed as a weighted combination of:
1. **Composition-match** score (`geometric_mean_fitness`)
2. **Phase-count** match score (`phase_count_fitness`, optional)

---

## Features
- **Serial and parallel** evolutionary algorithms (parallel mode uses `ProcessPoolExecutor`).
- **Automatic mode selection** based on available cores and population size.
- Configurable mutation strength and selection method.
- Interfaces with external **Flory-Huggins solvers** (`flory` package).

---

## Installation

Clone the repository and install locally:

```bash
git clone https://github.com/sophiahampe/phase_composition_evolution_package.git
cd phase_composition_evolution_package
pip install .
```

**Requirements**:
- Python ≥ 3.8  
- numpy  
- flory
- threadpoolctl (required for parallel execution mode)

---

## Quick Start Example

```python
import numpy as np
import flory
from phase_composition_evolution_package import evolve_interactions_auto


num_comp = 3
phi_means = np.full(num_comp, 1.0 / num_comp) #initial volume fractions
target_matrix = np.array([
    [1, 0, np.nan],  # Phase 1: comp1 fully present, comp2 absent, comp3 unconstrained
    [0, 1, np.nan]        # Phase 2: comp1 absent, comp2 fully present, comp3 unconstrained
])
target_phase_count = 2

log, *_ = evolve_interactions_auto(
    num_comp=num_comp,
    target_phase_count=target_phase_count,
    target_matrix=target_matrix,
    phi_means=phi_means,
    flory_class=flory.FloryHuggins,
    pop_size=32,
    n_generations=10,
    mutation_size=0.1,
    weight_phase_count=0.2,
    verbose=True
)

print("Best fitness:", log[-1]["fitness"].max())
print("Best χ matrix:\n", log[-1]["best_chis"])
```

---

## Repository Structure

```
phase_composition_evolution_package/
├── __init__.py         # Package entry points
├── simulator.py        # Run solver and extract phase compositions
├── optimizer.py        # Serial evolutionary algorithm
├── parallel.py         # Parallel evolutionary algorithm
├── composition.py      # Compute absolute compositions
├── metrics.py          # Fitness function
├── utils.py            # Utilities
```

---

## API Overview

**Main entry points:**
- `evolve_interactions` — Serial GA.
- `evolve_interactions_parallel` — Parallel GA.
- `evolve_interactions_auto` — Automatic mode selection.

**Core helpers:**
- `simulate_absolute_matrix` — Run solver & get absolute phase compositions.
- `compute_absolute_matrix` — Fractions/volumes → absolute compositions.
- `geometric_mean_fitness` — Composition-match metric.
- `phase_count_fitness` — Phase-count match metric.
- `mutate_matrix` — Gaussian mutation.

---
