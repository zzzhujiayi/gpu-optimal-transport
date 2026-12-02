"""Reproducible benchmarks. No CUDA fallback; real measurements only."""
import argparse
import csv
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
from src.utils import generate_points


def gpu_distance_time(x, y, backend, repeats):
    """CUDA-event timing on resident inputs; allocates a fresh output per call.

    CUDA events measure device elapsed time, not host allocation overhead.
    Calls are synchronized individually to avoid retaining multiple dense outputs.
    """
    import torch
    from src.distance import pairwise_distance
    samples = []
    for _ in range(3):
        out = pairwise_distance(x, y, backend)
        del out
    torch.cuda.synchronize()
    for _ in range(repeats):
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        out = pairwise_distance(x, y, backend)
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop) / 1000)
        del out
    return float(np.median(samples))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[256, 512, 1024, 2048])
    parser.add_argument("--dims", nargs="+", type=int, default=[2, 32])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--distance-repeats", type=int, default=20)
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--reg", type=float, default=0.05)
    parser.add_argument("--tol", type=float, default=1e-9)
    parser.add_argument("--check-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float64")
    parser.add_argument("--cpu-only", action="store_true", help="explicit CPU-only development run")
    parser.add_argument("--output", type=Path, default=Path("results/torch_cpu"))
    args = parser.parse_args()
    if min(args.sizes + args.dims + [args.repeats, args.distance_repeats]) < 1:
        parser.error("sizes, dimensions and repeat counts must be positive")
    import torch
    from src.sinkhorn_gpu import sinkhorn_gpu
    # Explicitly control PyTorch threads as well as the BLAS environment.
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    np_dtype = getattr(np, args.dtype)
    methods = ["torch_cpu"]
    metadata = {"arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "python": sys.version, "numpy": np.__version__, "platform": platform.platform(),
                "torch": torch.__version__, "cuda": torch.version.cuda,
                "cpu_baseline": "PyTorch CPU, same solver as GPU, single-thread",
                "torch_num_threads": torch.get_num_threads(),
                "torch_num_interop_threads": torch.get_num_interop_threads(),
                "cpu": platform.processor(), "slurm_job_id": os.getenv("SLURM_JOB_ID"),
                "thread_environment": {k: os.getenv(k) for k in
                                       ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]},
                "timing": "runtime excludes preparation/transfers; end_to_end includes validation, input transfer and output copy; JIT and warmup excluded",
                "memory": "GPU peak allocated tensor MiB (not reserved memory or total device use); CPU memory not measured"}
    if not args.cpu_only:
        from src.distance import load_extension
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required. Use --cpu-only only for development checks.")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        load_extension()
        methods += ["torch_gpu", "naive_gpu", "tiled_gpu"]
        metadata.update(torch=torch.__version__, cuda=torch.version.cuda,
                        gpu=torch.cuda.get_device_name(), gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
                        tf32=False)
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    fields = ["n", "dim", "dtype", "seed", "method", "repeat", "reg", "tol", "max_iter", "check_every",
              "runtime_seconds", "end_to_end_seconds", "distance_seconds", "distance_event_seconds",
              "iterations", "marginal_error", "converged", "transport_cost", "gpu_peak_allocated_mib",
              "cost_matrix_mib", "status"]
    with (args.output / "benchmark.csv").open("w", newline="") as bf, \
            (args.output / "convergence.csv").open("w", newline="") as hf:
        writer = csv.DictWriter(bf, fieldnames=fields)
        history_writer = csv.DictWriter(hf, fieldnames=["n", "dim", "dtype", "method", "iteration", "marginal_error"])
        writer.writeheader()
        history_writer.writeheader()
        for dim in args.dims:
            for n in args.sizes:
                inputs = generate_points(n, seed=args.seed, dim=dim, dtype=np_dtype)
                common = dict(reg=args.reg, max_iter=args.max_iter, tol=args.tol, check_every=args.check_every)
                for method in methods:
                    backend = method.split("_")[0]
                    row_base = dict(n=n, dim=dim, dtype=args.dtype, seed=args.seed, method=method,
                                    reg=args.reg, tol=args.tol, max_iter=args.max_iter, check_every=args.check_every,
                                    cost_matrix_mib=n * n * np.dtype(np_dtype).itemsize / 2**20)
                    try:
                        if method == "torch_cpu":
                            def solve():
                                return sinkhorn_gpu(*inputs, device="cpu", backend="torch",
                                                    dtype=getattr(torch, args.dtype), **common)
                            event_seconds = ""
                        else:
                            def solve():
                                return sinkhorn_gpu(*inputs, backend=backend, dtype=getattr(torch, args.dtype), **common)
                            # Compilation already completed above. Device-only distance microbenchmark.
                            dx, dy = [torch.as_tensor(v, device="cuda") for v in inputs[:2]]
                            event_seconds = gpu_distance_time(dx, dy, backend, args.distance_repeats)
                            del dx, dy
                        plan, info = solve()  # Full warmup, discarded.
                        del plan, info
                        for trial in range(args.repeats):
                            if method != "torch_cpu":
                                torch.cuda.synchronize()
                                torch.cuda.reset_peak_memory_stats()
                            start = time.perf_counter()
                            plan, info = solve()
                            if method != "torch_cpu":
                                torch.cuda.synchronize()
                            total = time.perf_counter() - start
                            row = dict(row_base, repeat=trial, status="ok", end_to_end_seconds=total,
                                       distance_event_seconds=event_seconds,
                                       gpu_peak_allocated_mib="" if method == "torch_cpu" else torch.cuda.max_memory_allocated() / 2**20)
                            row.update({k: info[k] for k in ["runtime_seconds", "distance_seconds", "iterations",
                                                           "marginal_error", "converged", "transport_cost"]})
                            writer.writerow(row)
                            bf.flush()
                            if trial == 0:
                                for point in info["history"]:
                                    history_writer.writerow(dict(n=n, dim=dim, dtype=args.dtype, method=method, **point))
                                hf.flush()
                            print(f"n={n} d={dim} {method} trial={trial}: {total:.4f}s, "
                                  f"iterations={info['iterations']}, converged={info['converged']}", flush=True)
                            del plan, info
                    except MemoryError:
                        writer.writerow(dict(row_base, status="cpu_out_of_memory"))
                        bf.flush()
                    except Exception as error:
                        if not args.cpu_only and isinstance(error, torch.cuda.OutOfMemoryError):
                            # Do not hide build failures or invalid kernel launches as OOM.
                            torch.cuda.empty_cache()
                            writer.writerow(dict(row_base, status="gpu_out_of_memory"))
                            bf.flush()
                        else:
                            raise
    print(f"Saved real measurements to {args.output}")


if __name__ == "__main__":
    main()
