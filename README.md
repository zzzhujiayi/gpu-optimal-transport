# GPU-Accelerated Optimal Transport

**CSCI 596 — Scientific Computing and Visualization, USC**

CPU and GPU implementations of log-domain Sinkhorn using **PyTorch on both
CPU and GPU**, with naive and shared-memory tiled CUDA kernels for pairwise squared
distances. Both kernels construct the cost matrix used by the GPU solver.
The CPU and standard GPU benchmarks call the same solver with different devices.
NumPy is retained only as a numerical reference in the tests.

## Results

Measured on **USC Discovery, NVIDIA Tesla P100 16 GB**, using float64 and a
single-thread PyTorch CPU baseline. Each number below is the median of three
end-to-end solves at **4,096 points per distribution**, including input transfer
and transport-plan copy to the CPU. Compilation and warmup are excluded.

| Dimension | Implementation | Runtime (s) | Speedup vs. PyTorch CPU |
| --- | --- | ---: | ---: |
| 2 | PyTorch CPU | 7.4168 | 1.0× |
| 2 | PyTorch GPU | 0.1468 | 50.5× |
| 2 | Naive CUDA + PyTorch | 0.1451 | 51.1× |
| 2 | Tiled CUDA + PyTorch | 0.1453 | 51.1× |
| 32 | PyTorch CPU | 4.1225 | 1.0× |
| 32 | PyTorch GPU | 0.1016 | 40.6× |
| 32 | Naive CUDA + PyTorch | 0.1079 | 38.2× |
| 32 | Tiled CUDA + PyTorch | 0.1003 | 41.1× |

![End-to-end runtime for 2D inputs](results/torch_cpu/figures/runtime_d2_float64.png)

**CUDA kernel comparison.** At n=4,096, the distance-only device timings were:

| Dimension | PyTorch (ms) | Naive CUDA (ms) | Tiled CUDA (ms) |
| --- | ---: | ---: | ---: |
| 2 | 2.486 | 0.480 | 0.724 |
| 32 | 2.582 | 8.816 | 1.132 |

At d=32, tiled CUDA reduced distance time by **7.79× vs. naive** and **2.28× vs.
PyTorch**. The full solver improved by only **7.0% vs. naive** and **1.3% vs.
PyTorch**, consistent with most time being spent outside distance construction.
At d=2, tiling was slower than the naive distance kernel; synchronization and
shared-memory overhead are a plausible explanation. Full-solver timings for the
GPU variants were close, so small differences should not be overinterpreted.

![Distance-only device time for 32D inputs](results/torch_cpu/figures/distance_d32_float64.png)

**Correctness and memory.** All **120 measured solves converged**, with maximum
absolute marginal error below **4.26e-10**. The largest difference in reported
transport cost across implementations for the same inputs was below **5.6e-17**.
The Discovery job also passed **11 tests and 34 subtests**, covering CPU/GPU plan
agreement, rectangular inputs, float32/float64 kernels, tile boundaries, and a
nondefault CUDA stream. Benchmark plan agreement at every size was not separately
checked; the full-plan comparisons are in the smaller numerical tests.

At n=4,096, peak allocated GPU tensor memory was approximately **632.6 MiB (d=2)**
and **634.4 MiB (d=32)** for all three GPU variants. Tiling did not reduce the
solver's measured peak allocation. One float64 cost matrix alone occupies 128 MiB;
the dense solver also needs other matrices and temporary tensors.

![Marginal-error convergence for 2D inputs](results/torch_cpu/figures/convergence_d2_float64.png)

The four convergence curves overlap, indicating consistent numerical behavior
across implementations. They show error versus iteration, not elapsed time.

Raw trials, a median summary, convergence histories, environment information and
all ten figures are in [results/torch_cpu/](results/torch_cpu/). Speedups are relative
to the single-thread PyTorch CPU implementation, not a multithreaded CPU baseline.
Using the same framework controls the NumPy/PyTorch difference; CPU and GPU still
use device-specific operator implementations.
The study uses one random seed and synthetic uniform distributions. Different
hardware, data and regularization may produce different results.

## Method

For positive probability weights `a` and `b`, Sinkhorn solves the
entropy-regularized optimal transport problem with squared-distance cost `C`:

$$
\min_{P \ge 0} \langle P,C\rangle + \varepsilon \sum_{i,j} P_{ij}(\log P_{ij}-1), \qquad P\mathbf{1}=a,\quad P^\top\mathbf{1}=b.
$$

CPU and GPU solvers use the same log-domain updates and stopping criterion.
`transport_cost` reports `sum(P*C)`, the unregularized cost term.

| Implementation | Cost matrix | Sinkhorn iterations |
| --- | --- | --- |
| PyTorch CPU (one thread) | PyTorch matrix operations | PyTorch logsumexp |
| PyTorch GPU | PyTorch matrix operations | PyTorch logsumexp |
| Naive CUDA + PyTorch | One thread per point pair | PyTorch logsumexp |
| Tiled CUDA + PyTorch | 16×16 output tiles; shared coordinate tiles | PyTorch logsumexp |

The tiled kernel reuses coordinates, with padded shared storage to reduce bank
conflicts. Marginal checks avoid constructing an extra full transport plan.
This remains a dense `O(n*m)` memory algorithm; logsumexp temporaries and the
returned plan still require dense storage.

## Reproduce

See [RUN_DISCOVERY.md](RUN_DISCOVERY.md) for setup and single-line commands.
The measured environment used **Python 3.11.9, NumPy 2.4.6, PyTorch 2.6.0+cu126,
GCC 13.3.0 and CUDA toolkit 12.6.3**. Exact package versions are recorded in
[requirements-discovery.txt](results/torch_cpu/requirements-discovery.txt).

Run from the project root, after installing CUDA-enabled PyTorch and dependencies:

```bash
python -m pytest -q tests
```

```bash
python -m scripts.benchmark --sizes 256 512 1024 2048 4096 --dims 2 32 --repeats 3
```

```bash
python -m scripts.plot_results
```

On Discovery, the job script runs tests before benchmarks:

```bash
sbatch --account=YOUR_ACCOUNT jobs/gpu.slurm full
```

For a short GPU test, replace `full` with `smoke`. For CPU-only development (PyTorch is still required):

```bash
python -m scripts.benchmark --cpu-only --sizes 32 64 --dims 2 --output results/torch_cpu/smoke
```

**Measurement settings:** n=256–4,096; d=2 and 32; float64; seed=42;
regularization=0.05; absolute tolerance=1e-9; check every 10 iterations;
maximum 1,000 iterations. Coordinates are uniform in `[0, 1/sqrt(d)]`, keeping
expected squared-distance scale comparable across dimensions. The measured
2D cases took 20–30 iterations; 32D cases took 10. Compare methods within each
input setting rather than attributing cross-dimension timings to dimension alone.

Each solver is warmed up once, then timed three times. End-to-end timing includes
validation, transfers and the final plan copy. Internal `runtime_seconds` excludes
input preparation/transfers and the output copy. Distance microbenchmarks use
resident GPU inputs, three warmups and the median of 20 individually synchronized
CUDA-event measurements. This event median is recorded in each solver-trial row;
it is not three independent distance microbenchmarks. GPU memory is PyTorch's peak
allocated tensor memory, excluding reserved cache, driver and extension memory.
CPU memory is not measured. PyTorch CPU intra-op and inter-op thread counts are both explicitly set to one;
BLAS thread limits are also one. These values are recorded in metadata. TF32 is disabled.
Nonconverged or failed solves are excluded from runtime/speedup figures.

## Project files

`src/`: solvers and CUDA loader · `cuda/`: custom kernels · `scripts/`: benchmarks
and plots · `jobs/`: Slurm job · `tests/`: numerical checks · `results/torch_cpu/`: measurements.

## References

- Marco Cuturi, [Sinkhorn Distances: Lightspeed Computation of Optimal Transport](https://arxiv.org/abs/1306.0895), NeurIPS 2013.
- [PyTorch C++/CUDA extensions](https://docs.pytorch.org/docs/stable/cpp_extension.html).
- [USC CARC GPU programming guide](https://www.carc.usc.edu/user-guides/advanced-hpc-programming/gpu-programming).
