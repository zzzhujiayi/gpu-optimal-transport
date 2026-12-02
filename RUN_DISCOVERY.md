# 在 USC Discovery 上运行

先 smoke test，再正式 benchmark。本包已包含 Discovery 作业 15249158 的 float64 实测结果。重新运行 full 会覆盖这些结果，请先备份。
所有 Linux 命令均在项目根目录执行。建议保留原文件夹作备份，再解压此版本。

## 1. 上传项目

可以用 CARC OnDemand 的 Files 上传项目 ZIP 并解压，也可以在 Windows PowerShell
从解压目录的上一级执行（把 YOUR_NETID 换成 USC NetID）：

```powershell
ssh YOUR_NETID@discovery.usc.edu "mkdir -p ~/cs596"
```

```powershell
scp -r .\gpu-optimal-transport YOUR_NETID@discovery.usc.edu:~/cs596/
```

```powershell
ssh YOUR_NETID@discovery.usc.edu
```

远程登录后：

```bash
cd ~/cs596/gpu-optimal-transport
```

```bash
myaccount
```

```bash
module spider gcc/13.3.0
```

```bash
module spider cuda/12.6.3
```

```bash
module spider python/3.11.9
```

`myaccount` 用来查可用的计算账户；后文 YOUR_ACCOUNT 指这里的 project account，
不是 NetID。下面的软件版本已在本次 Discovery 作业中成功使用。若模块不可用，先保存报错和 `module spider` 输出，
不要随意混用多个 CUDA/PyTorch 版本。

## 2. 创建环境（只需一次）

```bash
module purge
```

```bash
module load gcc/13.3.0 cuda/12.6.3 python/3.11.9
```

```bash
python -m venv .ot-venv
```

```bash
source .ot-venv/bin/activate
```

```bash
python -m pip install --upgrade pip setuptools wheel
```

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126
```

```bash
python -m pip install -r requirements.txt
```

```bash
python -c 'import torch; print(torch.__version__); print(torch.version.cuda)'
```

```bash
nvcc --version
```

这里选择 PyTorch 2.6.0 + CUDA 12.6 wheel，配 CUDA toolkit 12.6.3。
如果已有环境，先提供其 `module list`、`python -V`、`nvcc --version` 和
PyTorch 版本，再决定是否复用，避免破坏原环境。
登录节点上 `torch.cuda.is_available()` 为 False 不一定是安装失败；
GPU 检查应在获得 GPU 的 Slurm 作业内进行。

如果更改了 module 版本，必须同步修改 `jobs/gpu.slurm` 的 module load 行。
不要上传本地 Windows 虚拟环境。

## 3. 提交小测试

```bash
sbatch --account=YOUR_ACCOUNT jobs/gpu.slurm smoke
```

```bash
squeue -u "$USER"
```

记下提交返回的 job ID。例如 ID 为 123456 时：

```bash
tail -f slurm-123456.out
```

`Ctrl+C` 退出日志查看不会取消作业。取消作业用 `scancel 123456`。
首次编译扩展会花一些时间，编译输出留在日志中。
作业会先检查 GPU、编译 kernel 并运行全部测试，然后才运行小规模实验。
测试失败时立即停止，不会继续生成用于汇报的 benchmark。

小测试成功的标志：

- pytest 没有失败，GPU 测试没有跳过。
- `results/smoke/benchmark.csv` 中有 `numpy_cpu`、`torch_gpu`、`naive_gpu`、`tiled_gpu`。
- 所有正常测量行的 `converged` 是 True，`status` 是 ok。
- `results/smoke/figures/` 下生成图片。

## 4. 正式实验

确认小测试成功后再提交：

```bash
sbatch --account=YOUR_ACCOUNT jobs/gpu.slurm full
```

默认 n 为 256、512、1024、2048、4096；维度为 2 和 32；float64；每组 3 次。
申请一张 GPU、4 核 CPU、32 GB RAM，最长 2 小时；CPU BLAS 固定单线程。
可用 `sbatch --account=YOUR_ACCOUNT --gpus-per-task=a100:1 jobs/gpu.slurm full`
指定 A100（可能增加排队时间）。同一组比较应来自同一作业、同一 GPU。
请勿并发提交两个 full 作业写同一个 results 文件夹；程序会覆盖同名结果。

可选的 float32 实验单独输出，不覆盖 float64：

```bash
sbatch --account=YOUR_ACCOUNT jobs/gpu.slurm fp32
```

主要输出：

```text
results/benchmark.csv
results/convergence.csv
results/metadata.json
results/figures/runtime_d2_float64.png
results/figures/speedup_d2_float64.png
results/figures/convergence_d2_float64.png
results/figures/distance_d2_float64.png
results/figures/memory_d2_float64.png
```

d32 对应图也会生成。每张图对应明确维度和精度，避免混合比较。
若某行未收敛，先检查 iteration limit / tolerance，不将它作为有效加速比。
如果需要增加 max_iter，在 Slurm 文件的 benchmark 命令中对所有方法统一修改。
若结果全部被过滤，绘图脚本会报错，原始 CSV 仍会保存。
内存不足会写入 status；非法访存、编译失败等其他错误会直接终止作业。
Linux 因系统 RAM 耗尽杀掉进程时可能来不及写状态；保留 Slurm 日志排查。

## 5. 下载结果

在 Windows PowerShell 执行（目标路径可自行改动）：

```powershell
scp -r YOUR_NETID@discovery.usc.edu:~/cs596/gpu-optimal-transport/results .\discovery-results
```

```powershell
scp YOUR_NETID@discovery.usc.edu:~/cs596/gpu-optimal-transport/slurm-123456.out .\
```

README 已填入本次真实测量值。若重新测量，请使用新数据更新 README 的 Results。
当前代码中没有预设“tiled 一定更快”的结论；2D 数据下共享内存开销可能更大。

## 6. 最后上传 GitHub

上传解压后 gpu-optimal-transport 里面的全部文件与目录，包括本说明（README 有链接）及 `.gitignore`。
直接上传文件，不要把 ZIP 或整个外层文件夹作为一层额外目录上传。

不要上传 `.ot-venv/`、`.torch_extensions/`、`__pycache__/`、`.pytest_cache/`
或 `results/smoke/`。Slurm 日志留本地；环境版本已记录在 metadata.json，
安装包完整版本也在作业日志中，必要时另存一个 requirements-discovery.txt。
本次正式 Discovery 作业已通过 11 项测试和 34 个子测试，120 次正式测量全部收敛。

参考：

- [CARC GPU guide](https://www.carc.usc.edu/user-guides/advanced-hpc-programming/gpu-programming)
- [CARC Python guide](https://www.carc.usc.edu/user-guides/advanced-hpc-programming/programming-languages/python)
- [PyTorch version-specific installation commands](https://pytorch.org/get-started/previous-versions/)
