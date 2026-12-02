"""Reproducible inputs and shared input checks."""
import numpy as np


def generate_points(n, seed=42, dim=2, dtype=np.float64):
    if n < 1 or dim < 1:
        raise ValueError("n and dim must be positive")
    rng = np.random.default_rng(seed)
    # Keep expected squared distances comparable across feature dimensions.
    scale = np.sqrt(dim)
    x = (rng.random((n, dim)) / scale).astype(dtype)
    y = (rng.random((n, dim)) / scale).astype(dtype)
    return x, y, np.full(n, 1 / n, dtype=dtype), np.full(n, 1 / n, dtype=dtype)


def validate_inputs(x, y, a, b, reg, max_iter, tol, check_every):
    """Validate CPU arrays before transferring them to an accelerator."""
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1] or x.shape[1] == 0:
        raise ValueError("x and y must be nonempty point matrices with the same dimension")
    if a.shape != (len(x),) or b.shape != (len(y),) or len(a) == 0 or len(b) == 0:
        raise ValueError("a and b must match the point counts")
    if not all(np.isfinite(v).all() for v in (x, y, a, b)):
        raise ValueError("inputs must be finite")
    if np.any(a <= 0) or np.any(b <= 0):
        raise ValueError("log-domain solver requires strictly positive weights")
    if not np.isclose(a.sum(), 1, atol=1e-6) or not np.isclose(b.sum(), 1, atol=1e-6):
        raise ValueError("each distribution must sum to one")
    if not np.isfinite(reg) or reg <= 0 or not np.isfinite(tol) or tol <= 0:
        raise ValueError("reg and tol must be positive and finite")
    if not isinstance(max_iter, int) or max_iter < 1 or not isinstance(check_every, int) or check_every < 1:
        raise ValueError("max_iter and check_every must be positive integers")


def pairwise_squared_distances(x, y):
    C = np.sum(x * x, axis=1)[:, None] + np.sum(y * y, axis=1)[None, :] - 2 * (x @ y.T)
    return np.maximum(C, 0, out=C)
