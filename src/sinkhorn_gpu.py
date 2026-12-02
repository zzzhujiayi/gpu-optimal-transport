"""The same log-domain Sinkhorn iterations, with selectable distance backends."""
import time
import numpy as np
import torch
from src.distance import pairwise_distance, load_extension
from src.utils import validate_inputs


@torch.no_grad()
def sinkhorn_gpu(x, y, a, b, reg=0.05, max_iter=1000, tol=1e-9,
                 device=None, backend="torch", check_every=10,
                 dtype=torch.float64, return_numpy=True):
    # Explicit default: missing CUDA is an error, never a silent CPU benchmark.
    device = torch.device("cuda" if device is None else device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use device='cpu' only for functional tests")
    host = [v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v)
            for v in (x, y, a, b)]
    validate_inputs(*host, reg, max_iter, tol, check_every)
    x, y, a, b = [torch.as_tensor(v, dtype=dtype, device=device) for v in host]
    if backend in ("naive", "tiled"):
        if device.type != "cuda":
            raise ValueError("custom backends require CUDA")
        load_extension()  # Build time excluded from internal compute timing.
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    sync()
    start = time.perf_counter()
    C = pairwise_distance(x, y, backend)
    sync()
    distance_seconds = time.perf_counter() - start
    log_K = -C / reg
    log_a, log_b = a.log(), b.log()
    log_u, log_v = torch.zeros_like(a), torch.zeros_like(b)
    history = []
    for iteration in range(1, max_iter + 1):
        log_u = log_a - torch.logsumexp(log_K + log_v[None, :], dim=1)
        log_v = log_b - torch.logsumexp(log_K + log_u[:, None], dim=0)
        if iteration == 1 or iteration % check_every == 0 or iteration == max_iter:
            rows = (log_u + torch.logsumexp(log_K + log_v[None, :], dim=1)).exp()
            cols = (log_v + torch.logsumexp(log_K + log_u[:, None], dim=0)).exp()
            error = torch.maximum((rows - a).abs().max(), (cols - b).abs().max()).item()
            history.append({"iteration": iteration, "marginal_error": error})
            if error <= tol:
                break
    P = (log_u[:, None] + log_K + log_v[None, :]).exp()
    cost = (P * C).sum().item()
    sync()
    elapsed = time.perf_counter() - start
    info = {"iterations": iteration, "marginal_error": error, "converged": error <= tol,
            "runtime_seconds": elapsed, "distance_seconds": distance_seconds,
            "transport_cost": cost, "history": history, "device": str(device), "backend": backend}
    return (P.cpu().numpy() if return_numpy else P), info
