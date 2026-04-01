"""
NSGA-II multi-objective optimization algorithm.

Pure Python implementation matching R's nsga2R package behavior.
No external optimization dependencies required.
"""

import numpy as np
from joblib import Parallel, delayed


def _dominates(obj_a, obj_b):
    """Check if solution a dominates solution b (all objectives minimized)."""
    at_least_one_better = False
    for a, b in zip(obj_a, obj_b):
        if a > b:
            return False
        if a < b:
            at_least_one_better = True
    return at_least_one_better


def _fast_non_dominated_sort(objectives):
    """Fast non-dominated sorting (Deb et al. 2002)."""
    n = len(objectives)
    domination_count = np.zeros(n, dtype=int)
    dominated_set = [[] for _ in range(n)]
    rank = np.zeros(n, dtype=int)
    fronts = [[]]

    for p in range(n):
        for q in range(p + 1, n):
            if _dominates(objectives[p], objectives[q]):
                dominated_set[p].append(q)
            elif _dominates(objectives[q], objectives[p]):
                domination_count[p] += 1
        if domination_count[p] == 0:
            rank[p] = 0
            fronts[0].append(p)

    i = 0
    while len(fronts[i]) > 0:
        next_front = []
        for p in fronts[i]:
            for q in dominated_set[p]:
                domination_count[q] -= 1
                if domination_count[q] == 0:
                    rank[q] = i + 1
                    next_front.append(q)
        i += 1
        fronts.append(next_front)

    return rank, fronts[:-1]


def _crowding_distance(objectives, front):
    """Compute crowding distance for solutions in a front."""
    n = len(front)
    if n <= 2:
        return np.full(n, np.inf)

    distances = np.zeros(n)
    n_obj = len(objectives[0])

    for m in range(n_obj):
        obj_values = np.array([objectives[front[i]][m] for i in range(n)])
        sorted_idx = np.argsort(obj_values)
        distances[sorted_idx[0]] = np.inf
        distances[sorted_idx[-1]] = np.inf

        obj_range = obj_values[sorted_idx[-1]] - obj_values[sorted_idx[0]]
        if obj_range == 0:
            continue

        for i in range(1, n - 1):
            distances[sorted_idx[i]] += (
                obj_values[sorted_idx[i + 1]] - obj_values[sorted_idx[i - 1]]
            ) / obj_range

    return distances


def _tournament_selection(population, objectives, ranks, crowding, tour_size=2):
    """Binary tournament selection based on rank and crowding distance."""
    n = len(population)
    selected = []

    for _ in range(n):
        candidates = np.random.choice(n, size=tour_size, replace=False)
        winner = candidates[0]
        for c in candidates[1:]:
            if ranks[c] < ranks[winner]:
                winner = c
            elif ranks[c] == ranks[winner] and crowding[c] > crowding[winner]:
                winner = c
        selected.append(population[winner])

    return np.array(selected)


def _sbx_crossover(parent1, parent2, eta=5, prob=0.7):
    """Simulated Binary Crossover (SBX) with bounds."""
    if np.random.random() > prob:
        return parent1.copy(), parent2.copy()

    child1 = parent1.copy()
    child2 = parent2.copy()

    for i in range(len(parent1)):
        if np.random.random() > 0.5:
            continue

        if abs(parent1[i] - parent2[i]) < 1e-14:
            continue

        y1 = min(parent1[i], parent2[i])
        y2 = max(parent1[i], parent2[i])

        rand = np.random.random()
        beta = 1.0 + (2.0 * (y1 - 0.0) / (y2 - y1 + 1e-14))
        alpha = 2.0 - beta ** (-(eta + 1.0))

        if rand <= 1.0 / alpha:
            betaq = (rand * alpha) ** (1.0 / (eta + 1.0))
        else:
            betaq = (1.0 / (2.0 - rand * alpha)) ** (1.0 / (eta + 1.0))

        child1[i] = 0.5 * ((1 + betaq) * parent1[i] + (1 - betaq) * parent2[i])
        child2[i] = 0.5 * ((1 - betaq) * parent1[i] + (1 + betaq) * parent2[i])

    return child1, child2


def _polynomial_mutation(individual, eta=10, prob=0.2):
    """Polynomial mutation with bounds."""
    mutated = individual.copy()
    n = len(mutated)

    for i in range(n):
        if np.random.random() > prob:
            continue

        delta = max(mutated[i] - 0.0, 1.0 - mutated[i] + 1e-14)
        rand = np.random.random()
        mut_pow = 1.0 / (eta + 1.0)

        if rand < 0.5:
            xy = 1.0 - mutated[i]
            val = 2.0 * rand + (1.0 - 2.0 * rand) * (1.0 - xy) ** (eta + 1.0)
            deltaq = val ** mut_pow - 1.0
        else:
            xy = mutated[i]
            val = 2.0 * (1.0 - rand) + 2.0 * (rand - 0.5) * (1.0 - xy) ** (eta + 1.0)
            deltaq = 1.0 - val ** mut_pow

        mutated[i] = np.clip(mutated[i] + deltaq, 0.0, 1.0)

    return mutated


def _bounded_sbx_crossover(parent1, parent2, lower, upper, eta=5, prob=0.7):
    """SBX crossover with explicit bounds."""
    if np.random.random() > prob:
        return parent1.copy(), parent2.copy()

    child1 = parent1.copy()
    child2 = parent2.copy()

    for i in range(len(parent1)):
        if np.random.random() > 0.5:
            continue

        if abs(parent1[i] - parent2[i]) < 1e-14:
            continue

        y1 = min(parent1[i], parent2[i])
        y2 = max(parent1[i], parent2[i])

        range_val = upper[i] - lower[i]
        if range_val < 1e-14:
            continue

        beta = 1.0 + (2.0 * (y1 - lower[i]) / (y2 - y1 + 1e-14))
        alpha = 2.0 - beta ** (-(eta + 1.0))
        rand = np.random.random()

        if rand <= 1.0 / alpha:
            betaq = (rand * alpha) ** (1.0 / (eta + 1.0))
        else:
            betaq = (1.0 / (2.0 - rand * alpha)) ** (1.0 / (eta + 1.0))

        child1[i] = 0.5 * ((1 + betaq) * parent1[i] + (1 - betaq) * parent2[i])
        child2[i] = 0.5 * ((1 - betaq) * parent1[i] + (1 + betaq) * parent2[i])

    child1 = np.clip(child1, lower, upper)
    child2 = np.clip(child2, lower, upper)

    return child1, child2


def _bounded_polynomial_mutation(individual, lower, upper, eta=10, prob=0.2):
    """Polynomial mutation with explicit bounds."""
    mutated = individual.copy()
    n = len(mutated)

    for i in range(n):
        if np.random.random() > prob:
            continue

        range_val = upper[i] - lower[i]
        if range_val < 1e-14:
            continue

        delta1 = (mutated[i] - lower[i]) / range_val
        delta2 = (upper[i] - mutated[i]) / range_val
        rand = np.random.random()
        mut_pow = 1.0 / (eta + 1.0)

        if rand < 0.5:
            xy = 1.0 + delta1
            val = 2.0 * rand + (1.0 - 2.0 * rand) * xy ** (-(eta + 1.0))
            deltaq = val ** mut_pow - 1.0
        else:
            xy = 1.0 + delta2
            val = 2.0 * (1.0 - rand) + 2.0 * (rand - 0.5) * xy ** (-(eta + 1.0))
            deltaq = 1.0 - val ** mut_pow

        mutated[i] = mutated[i] + deltaq * range_val

    return np.clip(mutated, lower, upper)


def nsga2R(fn, varNo, objDim, lowerBounds, upperBounds, popSize=100,
           tourSize=2, generations=10, cprob=0.7, XoverDistIdx=5,
           mprob=0.2, MuDistIdx=10, fn_args=None, cores=1):
    """
    NSGA-II multi-objective optimization algorithm.

    Matches R's nsga2R() from the nsga2R package.

    Parameters
    ----------
    fn : callable
        Objective function. Signature: fn(parameter_values, fn_args) -> list of objectives.
    varNo : int
        Number of decision variables.
    objDim : int
        Number of objectives.
    lowerBounds : array-like
        Lower bounds for each variable.
    upperBounds : array-like
        Upper bounds for each variable.
    popSize : int
        Population size. Default: 100.
    tourSize : int
        Tournament size for selection. Default: 2.
    generations : int
        Number of generations. Default: 10.
    cprob : float
        Crossover probability. Default: 0.7.
    XoverDistIdx : float
        Crossover distribution index (eta). Default: 5.
    mprob : float
        Mutation probability. Default: 0.2.
    MuDistIdx : float
        Mutation distribution index (eta). Default: 10.
    fn_args : dict, optional
        Additional arguments passed to fn.
    cores : int
        Number of parallel cores for evaluation. Default: 1.

    Returns
    -------
    dict
        Dictionary with keys:
        - 'parameters': Pareto-optimal parameter sets (n_pareto x varNo)
        - 'objectives': Pareto-optimal objective values (n_pareto x objDim)
        - 'paretoFrontRank': Rank of each solution (0 = Pareto front)
        - 'crowdingDistance': Crowding distance for each solution
        - 'all_parameters': All evaluated parameters
        - 'all_objectives': All evaluated objectives
    """
    lowerBounds = np.asarray(lowerBounds, dtype=float)
    upperBounds = np.asarray(upperBounds, dtype=float)

    if fn_args is None:
        fn_args = {}

    pop_size = popSize
    n_var = varNo
    n_obj = objDim

    # Initialize population (normalized to [0, 1])
    population = np.random.uniform(0, 1, size=(pop_size, n_var))

    # Denormalize for evaluation
    def denormalize(ind):
        return lowerBounds + ind * (upperBounds - lowerBounds)

    # Evaluate initial population
    def evaluate_single(ind):
        params = denormalize(ind)
        try:
            objectives = fn(params, fn_args)
            return np.asarray(objectives, dtype=float)
        except Exception:
            return np.full(n_obj, 1e6)

    if cores > 1:
        objectives = np.array(
            Parallel(n_jobs=cores)(
                delayed(evaluate_single)(ind) for ind in population
            )
        )
    else:
        objectives = np.array([evaluate_single(ind) for ind in population])

    all_parameters = [denormalize(ind) for ind in population]
    all_objectives = [obj.tolist() for obj in objectives]

    # Evolutionary loop
    for gen in range(generations):
        # Create offspring
        offspring = []

        # Tournament selection
        ranks, fronts = _fast_non_dominated_sort(objectives)
        crowding = np.zeros(pop_size)
        for front in fronts:
            if len(front) > 0:
                cd = _crowding_distance(objectives, front)
                for i, idx in enumerate(front):
                    crowding[idx] = cd[i]

        selected = _tournament_selection(
            population, objectives, ranks, crowding, tourSize
        )

        # Crossover and mutation
        for i in range(0, len(selected) - 1, 2):
            p1 = selected[i]
            p2 = selected[i + 1]

            c1, c2 = _bounded_sbx_crossover(
                p1, p2, np.zeros(n_var), np.ones(n_var),
                eta=XoverDistIdx, prob=cprob
            )
            c1 = _bounded_polynomial_mutation(
                c1, np.zeros(n_var), np.ones(n_var),
                eta=MuDistIdx, prob=mprob
            )
            c2 = _bounded_polynomial_mutation(
                c2, np.zeros(n_var), np.ones(n_var),
                eta=MuDistIdx, prob=mprob
            )

            offspring.extend([c1, c2])

        offspring = np.array(offspring[:pop_size])

        # Evaluate offspring
        if cores > 1:
            off_objectives = np.array(
                Parallel(n_jobs=cores)(
                    delayed(evaluate_single)(ind) for ind in offspring
                )
            )
        else:
            off_objectives = np.array([evaluate_single(ind) for ind in offspring])

        # Combine parent and offspring
        combined_pop = np.vstack([population, offspring])
        combined_obj = np.vstack([objectives, off_objectives])

        # Non-dominated sorting on combined population
        combined_ranks, combined_fronts = _fast_non_dominated_sort(combined_obj)

        # Environmental selection
        new_population = []
        new_objectives = []
        front_idx = 0

        while front_idx < len(combined_fronts) and len(new_population) + len(combined_fronts[front_idx]) <= pop_size:
            for idx in combined_fronts[front_idx]:
                new_population.append(combined_pop[idx])
                new_objectives.append(combined_obj[idx])
            front_idx += 1

        # Fill remaining with crowding distance
        remaining = pop_size - len(new_population)
        if remaining > 0 and front_idx < len(combined_fronts):
            last_front = combined_fronts[front_idx]
            cd = _crowding_distance(combined_obj, last_front)
            sorted_by_cd = np.argsort(-cd)
            for i in sorted_by_cd[:remaining]:
                new_population.append(combined_pop[last_front[i]])
                new_objectives.append(combined_obj[last_front[i]])

        population = np.array(new_population)
        objectives = np.array(new_objectives)

        # Track all evaluated
        for ind in population:
            all_parameters.append(denormalize(ind).tolist())
        for obj in objectives:
            all_objectives.append(obj.tolist())

    # Final non-dominated sorting
    final_ranks, final_fronts = _fast_non_dominated_sort(objectives)

    # Extract Pareto front (rank 0)
    pareto_idx = final_fronts[0] if len(final_fronts) > 0 else []
    pareto_params = np.array([denormalize(population[i]) for i in pareto_idx])
    pareto_obj = objectives[pareto_idx]

    # Compute crowding distance for Pareto front
    pareto_crowding = _crowding_distance(objectives, pareto_idx) if len(pareto_idx) > 0 else np.array([])

    result = {
        'parameters': pareto_params if len(pareto_idx) > 0 else np.empty((0, n_var)),
        'objectives': pareto_obj if len(pareto_idx) > 0 else np.empty((0, n_obj)),
        'paretoFrontRank': np.zeros(len(pareto_idx), dtype=int),
        'crowdingDistance': pareto_crowding,
        'all_parameters': np.array(all_parameters),
        'all_objectives': np.array(all_objectives),
    }

    return result
