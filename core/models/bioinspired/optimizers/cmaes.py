from collections.abc import Callable, Sequence

import numpy as np


def cmaes(
    objective: Callable[[np.ndarray], float],
    bounds: Sequence[tuple[float, float]],
    seed: int,
    maxiter: int = 300,
    sigma0: float = 0.0,
    normalize_search: bool = False,
    boundary_penalty: bool = False,
) -> np.ndarray:
    """Minimize within the box and return coefficients in the original coordinates."""
    import cma

    low, high = np.asarray(bounds, dtype=float).T
    options = {
        "bounds": [low.tolist(), high.tolist()],
        "seed": seed,
        "verbose": -9,
        "maxiter": maxiter,
    }
    x0 = ((low + high) / 2.0).tolist()
    auto_sigma = float(np.mean(high - low) / 4.0)
    scaled_objective = None
    if normalize_search:
        scaled_objective = cma.ScaleCoordinates(objective, lower=low, upper=high)
        options["bounds"] = [0.0, 1.0]
        x0 = [0.5] * len(low)
        auto_sigma = 0.25

    if boundary_penalty:
        options["BoundaryHandler"] = cma.BoundPenalty
    if len(low) == 1:
        # With all exponents fixed, pycma cannot apply its per-axis std cap.
        options["maxstd"] = np.inf

    strategy = cma.CMAEvolutionStrategy(x0, sigma0 or auto_sigma, options)
    strategy.optimize(scaled_objective if scaled_objective is not None else objective)
    best = strategy.result.xbest
    if scaled_objective is not None:
        best = scaled_objective.transform(best)
    return np.asarray(best)
