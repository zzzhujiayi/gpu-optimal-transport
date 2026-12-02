# 在 USC Discovery 上运行

本项目正式使用 PyTorch CPU 基线，与 PyTorch GPU 和两种 CUDA 距离 kernel 比较。
CPU 和 GPU 使用同一个 solver；CPU 的 intra-op、inter-op 线程数均固定为 1。
本包已包含作业 15273321 的正式结果：120 次测量全部收敛，11 项测试及 34 个子测试通过。
所有命令均为单行，逐条执行。重跑前请备份 results/torch_cpu/，同名结果会被覆盖。

## 环境

在 Discovery 的项目根目录执行。可以使用 ~/cs596/gpu-optimal-transport。

```bash
module purge
```

```bash
module load gcc/13.3.0 cuda/12.6.3 python/3.11.9
```

首次使用时创建环境；已有环境则跳过这一条：

```bash
python -m venv .ot-venv
```

```bash
source .ot-venv/bin/activate
```

限制登录节点上的线程，避免 OpenBLAS 创建过多线程：

```bash
export OPENBLAS_NUM_THREADS=1
```

```bash
export OMP_NUM_THREADS=1
```

```bash
export MKL_NUM_THREADS=1
```

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126
```

```bash
python -m pip install -r requirements.txt
```

实测包版本见 results/torch_cpu/requirements-discovery.txt；主要环境见 metadata.json。
登录节点未分配 GPU，因此不要用登录节点上的 CUDA 可见性判断 GPU 安装是否成功。
更改 module 版本时，同步修改 jobs/gpu.slurm 的 module load 行。

## 提交作业

查看计算账户，将 YOUR_ACCOUNT 换成自己的可用 project account：

```bash
myaccount
```

可选小测试（源码正确性测试 + 小规模 benchmark）：

```bash
sbatch --account=YOUR_ACCOUNT --gpus-per-task=p100:1 jobs/gpu.slurm smoke
```

直接提交正式实验：

```bash
sbatch --account=YOUR_ACCOUNT --gpus-per-task=p100:1 jobs/gpu.slurm full
```

full 会先运行正确性测试，再执行 n=256、512、1024、2048、4096，d=2、32，
float64，每组 3 次测量。申请一张 P100、4 核 CPU、32 GB RAM，最长 2 小时。
如不指定 GPU 型号，删除 --gpus-per-task=p100:1 即可使用脚本的一张 GPU 默认设置。
所有方法在同一作业内运行。不要并发提交两个 full 作业写相同输出目录。
Slurm 脚本会自动加载模块、激活已有环境和设置线程数，不需要重新安装依赖。

```bash
squeue -u "$USER"
```

将 JOBID 替换为提交返回的数字：

```bash
tail -f slurm-JOBID.out
```

Ctrl+C 只退出日志查看，不取消作业。日志中的 CPU 方法应为 torch_cpu。
首次编译扩展需要一些时间；TORCH_CUDA_ARCH_LIST 未设置的提示本身不是测试失败。

## 结果

正式结果位于 results/torch_cpu/，smoke 位于 results/torch_cpu/smoke/。
可选 float32 实验用 jobs/gpu.slurm fp32，输出至 results/torch_cpu/fp32/。

正式输出包括 benchmark.csv、convergence.csv、metadata.json 和 figures/。
本包还根据实测数据整理了 summary.csv 与 requirements-discovery.txt；这两个文件
不会由 benchmark 自动更新。重跑后需重新汇总它们，并同步更新 README。

重新绘图：

```bash
python -m scripts.plot_results
```

打包正式结果和实际作业日志：

```bash
tar -czf discovery-pytorch-results.tar.gz results/torch_cpu slurm-JOBID.out
```

Windows PowerShell/CMD 下载（替换 YOUR_NETID 和本地目标目录）：

```cmd
scp YOUR_NETID@discovery.usc.edu:~/cs596/gpu-optimal-transport/discovery-pytorch-results.tar.gz "C:\Users\YOUR_WINDOWS_USER\Desktop\discovery-pytorch-results.tar.gz"
```

## GitHub 上传

上传本包 gpu-optimal-transport 文件夹内的全部内容，保留 results/torch_cpu/ 路径。
不要上传虚拟环境、编译缓存、smoke 数据和 Slurm 日志。
如果已有旧版本，删除旧 results/ 根目录下的 NumPy 实验文件与 figures/，
以本包的 results/torch_cpu/ 为正式结果；同时更新 scripts/、jobs/ 和 README。
NumPy solver 保留在 src/ 中作为正确性参考，不在正式性能 benchmark 内。
