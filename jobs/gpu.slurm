#!/bin/bash
#SBATCH --job-name=sinkhorn-ot
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project root}"
module purge
# Keep these identical to the modules used to create the virtual environment.
module load gcc/13.3.0 cuda/12.6.3 python/3.11.9
source .ot-venv/bin/activate

# A single-thread CPU baseline; record these settings with the measurements.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MAX_JOBS=2
export TORCH_EXTENSIONS_DIR="$PWD/.torch_extensions"

nvidia-smi
nvcc --version
module list
python -m pip freeze
python -u -c 'import torch; print("PyTorch", torch.__version__, "CUDA", torch.version.cuda); assert torch.cuda.is_available(), "GPU not visible"; torch.backends.cuda.matmul.allow_tf32 = False'
# Fails immediately on compilation or numerical errors; CUDA tests cannot skip
# silently because CUDA availability was asserted above.
python -m pytest -q tests

mode="${1:-smoke}"
case "$mode" in
  smoke)
    python -u -m scripts.benchmark --sizes 64 128 --dims 2 32 --repeats 1 --distance-repeats 5 --output results/torch_cpu/smoke
    python -m scripts.plot_results --input results/torch_cpu/smoke
    ;;
  full)
    python -u -m scripts.benchmark --sizes 256 512 1024 2048 4096 --dims 2 32 --repeats 3 --output results/torch_cpu
    python -m scripts.plot_results --input results/torch_cpu
    ;;
  fp32)
    python -u -m scripts.benchmark --sizes 256 512 1024 2048 4096 --dims 2 32 --repeats 3 --dtype float32 --tol 1e-7 --output results/torch_cpu/fp32
    python -m scripts.plot_results --input results/torch_cpu/fp32
    ;;
  *) echo "Usage: sbatch --account=YOUR_ACCOUNT jobs/gpu.slurm [smoke|full|fp32]" >&2; exit 2 ;;
esac
