"""Plot measured runtimes, speedups, distance timings, memory and convergence."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/torch_cpu"))
    args = parser.parse_args()
    data = pd.read_csv(args.input / "benchmark.csv")
    if "torch_cpu" not in set(data.method):
        raise RuntimeError("Expected torch_cpu baseline; do not use the old NumPy results.")
    # Failed/nonconverged solvers must not contribute to a claimed speedup.
    valid = data[(data.status == "ok") & data.converged.astype(str).str.lower().eq("true")]
    if valid.empty:
        raise RuntimeError("No converged runs. Inspect tolerances and iteration limit.")
    out = args.input / "figures"
    out.mkdir(exist_ok=True)
    for (dim, dtype), group in valid.groupby(["dim", "dtype"]):
        suffix = f"d{dim}_{dtype}"
        for column, label, name in [
            ("end_to_end_seconds", "End-to-end runtime (s)", "runtime"),
            ("distance_event_seconds", "Distance device time (s)", "distance"),
            ("gpu_peak_allocated_mib", "Peak allocated GPU memory (MiB)", "memory")]:
            fig, ax = plt.subplots(figsize=(6.5, 4))
            for method, runs in group.groupby("method", sort=False):
                values = runs.groupby("n")[column].agg(["median", "min", "max"]).dropna()
                if values.empty:
                    continue
                ax.plot(values.index, values["median"], "o-", label=method)
                ax.fill_between(values.index, values["min"], values["max"], alpha=0.12)
            if ax.lines:
                ax.set(xlabel="Points per distribution (n)", ylabel=label, title=f"d={dim}, {dtype}")
                ax.set_xscale("log", base=2)
                ax.set_yscale("log")
                ax.grid(alpha=0.25)
                ax.legend()
                fig.tight_layout()
                fig.savefig(out / f"{name}_{suffix}.png", dpi=170)
            plt.close(fig)
        pivot = group.groupby(["n", "method"]).end_to_end_seconds.median().unstack()
        fig, ax = plt.subplots(figsize=(6.5, 4))
        if "torch_cpu" in pivot:
            for method in pivot.columns:
                if method == "torch_cpu":
                    continue
                speedup = (pivot.torch_cpu / pivot[method]).dropna()
                ax.plot(speedup.index, speedup, "o-", label=method)
            if ax.lines:
                ax.axhline(1, color="gray", linestyle="--")
                ax.set(xlabel="Points per distribution (n)", ylabel="PyTorch CPU / GPU end-to-end runtime",
                       title=f"Speedup: d={dim}, {dtype}")
                ax.set_xscale("log", base=2)
                ax.legend()
                ax.grid(alpha=0.25)
                fig.tight_layout()
                fig.savefig(out / f"speedup_{suffix}.png", dpi=170)
        plt.close(fig)
    history = pd.read_csv(args.input / "convergence.csv")
    for (dim, dtype), group in history.groupby(["dim", "dtype"]):
        n = group.n.max()
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for method, runs in group[group.n == n].groupby("method", sort=False):
            ax.semilogy(runs.iteration, runs.marginal_error.clip(lower=1e-18), label=method)
        ax.set(xlabel="Iteration", ylabel="Maximum absolute marginal error",
               title=f"n={n}, d={dim}, {dtype}")
        ax.legend()
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(out / f"convergence_d{dim}_{dtype}.png", dpi=170)
        plt.close(fig)
    print(f"Saved figures to {out}")


if __name__ == "__main__":
    main()
