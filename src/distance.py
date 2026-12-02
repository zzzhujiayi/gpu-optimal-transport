"""Squared-distance backends. CUDA extension is compiled only when requested."""
from functools import lru_cache
from pathlib import Path
import torch


@lru_cache(maxsize=1)
def load_extension():
    from torch.utils.cpp_extension import load
    source = Path(__file__).resolve().parents[1] / "cuda" / "distance_kernel.cu"
    return load(name="ot_distance_v1", sources=[str(source)],
                extra_cuda_cflags=["-O3"], extra_cflags=["-O3"], verbose=True)


def pairwise_distance(x, y, backend="torch"):
    if backend not in ("torch", "naive", "tiled"):
        raise ValueError("backend must be torch, naive, or tiled")
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
        raise ValueError("x and y must have matching feature dimensions")
    if x.dtype != y.dtype or x.device != y.device:
        raise ValueError("x and y must have the same dtype and device")
    if backend == "torch":
        return (torch.sum(x * x, dim=1)[:, None] + torch.sum(y * y, dim=1)[None, :]
                - 2 * (x @ y.T)).clamp_min_(0)
    if not x.is_cuda:
        raise ValueError("custom distance kernels require CUDA tensors")
    if x.requires_grad or y.requires_grad:
        raise ValueError("custom distance kernels do not implement autograd")
    return load_extension().distance(x.contiguous(), y.contiguous(), backend == "tiled")
