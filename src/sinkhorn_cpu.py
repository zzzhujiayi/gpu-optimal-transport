"""Dense, entropy-regularized optimal transport using NumPy."""
import time
import numpy as np
from src.utils import pairwise_squared_distances, validate_inputs


def logsumexp(x, axis):
    maximum = np.max(x, axis=axis, keepdims=True)
    return np.squeeze(maximum + np.log(np.sum(np.exp(x - maximum), axis=axis, keepdims=True)), axis)


def sinkhorn_cpu(x, y, a, b, reg=0.05, max_iter=1000, tol=1e-9,
                 check_every=10, dtype=np.float64):
    x, y, a, b = [np.asarray(v, dtype=dtype) for v in (x, y, a, b)]
    validate_inputs(x, y, a, b, reg, max_iter, tol, check_every)
    start = time.perf_counter()
    C = pairwise_squared_distances(x, y)
    distance_seconds = time.perf_counter() - start
    log_K = -C / reg
    log_a, log_b = np.log(a), np.log(b)
    log_u, log_v = np.zeros_like(a), np.zeros_like(b)
    history = []
    for iteration in range(1, max_iter + 1):
        log_u = log_a - logsumexp(log_K + log_v[None, :], axis=1)
        log_v = log_b - logsumexp(log_K + log_u[:, None], axis=0)
        if iteration == 1 or iteration % check_every == 0 or iteration == max_iter:
            # Check marginals without materializing another dense transport plan.
            rows = np.exp(log_u + logsumexp(log_K + log_v[None, :], axis=1))
            cols = np.exp(log_v + logsumexp(log_K + log_u[:, None], axis=0))
            error = float(max(np.max(np.abs(rows - a)), np.max(np.abs(cols - b))))
            history.append({"iteration": iteration, "marginal_error": error})
            if error <= tol:
                break
    P = np.exp(log_u[:, None] + log_K + log_v[None, :])
    cost = float(np.sum(P * C))
    return P, {"iterations": iteration, "marginal_error": error,
               "converged": error <= tol, "runtime_seconds": time.perf_counter() - start,
               "distance_seconds": distance_seconds, "transport_cost": cost,
               "history": history, "device": "cpu"}
