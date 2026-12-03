# 同一 LIBERO 任务评测 20 回合

更新日期：2026-11-22。项目目录：`/home/hysun/reproductions/pi0`。

继续使用两个入口：模型服务端 `examples/libero/serve_base.py` 与仿真评测客户端 `examples/libero/main.py`。本说明沿用上次实验的基础权重 `/home/hysun/models/openpi/pi05_base`，以及该任务 45 条演示计算出的归一化统计。

## 参数与评测逻辑

客户端将 `--args.num-trials-per-task 1` 改成 `--args.num-trials-per-task 20`，命令行参数会覆盖 `main.py` 默认的 50 回合。保留 `--args.task-suite-name libero_spatial --args.task-id 0`。

服务端加载模型一次并响应推理请求。客户端内部循环 20 回合，每回合先重置环境，再使用 `initial_states[episode_idx]` 初始化，执行至成功或步数上限。这个任务的初始状态文件包含 50 个预设状态；20 回合使用索引 0 到 19。`--args.seed 7` 保持与上次一致，它不是“运行 7 次”的意思，也不表示 20 回合全部重放同一初始状态。

成功率 = 成功回合数 / 20，例如成功 7 回合即 35%。这 20 回合会产生 20 个编号视频。回合数量不能超过该任务的预设初态数量，当前脚本会在开始回合前检查。

2026-11-22 已修正 `main.py` 的两处结果问题：视频文件名加入回合编号，避免覆盖；控制循环中的程序异常会中止并记录堆栈，避免将程序错误统计为模型失败。8 项本地控制流程检查通过，其中 20 回合检查使用外部服务与仿真器的测试替身；尚未替用户启动 GPU 评测。

## 1. 终端 A 申请 GPU

先登录 HPC；若终端已在 HPC，省略 `ssh hpc`。

```bash
ssh hpc
srun -p compute --job-name=pi05-base-20 \
  --nodes=1 --ntasks=1 \
  --gres=gpu:a100-pcie-40gb:1 \
  --cpus-per-task=4 --mem=32G \
  --time=01:00:00 --pty bash -i
hostname
echo "$SLURM_JOB_ID"
```

等待分配成功后，记下作业号并保留终端 A。A100 40GB、4 核、最长 1 小时，按集群指南约预扣 10.2 点，提前结束返还未用时长对应部分；以系统计费为准。资源空闲情况会变化，申请可能排队。

## 2. 终端 A 启动服务端并保存加载记录

以下命令在已分配的计算节点执行。环境与归一化统计已经准备好。

```bash
cd /home/hysun/reproductions/pi0
export OPENPI_DATA_HOME=/home/hysun/models/openpi
export PYTHONPATH="$PWD:$PWD/src:$PWD/packages/openpi-client/src"
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.6
export JAX_PLATFORMS=cuda

RUN=/home/hysun/runs/libero/pi05_base/job_${SLURM_JOB_ID}_20episodes
mkdir -p "$RUN"
set -o pipefail

/home/hysun/miniconda3/envs/pi0/bin/python -u \
  /home/hysun/reproductions/pi0/examples/libero/serve_base.py \
  --checkpoint-dir /home/hysun/models/openpi/pi05_base \
  --norm-stats-dir /home/hysun/datasets/libero_spatial_black_bowl/openpi_assets \
  --port 8000 2>&1 | tee "$RUN/server.log"
```

`server.log` 会保存服务端打印的 `Checkpoint` 和 `Normalization` 路径。服务端持续占用这个终端；首次推理还可能需要 JAX 编译时间。

## 3. 终端 B 加入同一份资源

新开终端登录 HPC，把 `123456` 换成终端 A 的真实作业号。

```bash
ssh hpc
srun --jobid=123456 --overlap --nodes=1 --ntasks=1 \
  --cpus-per-task=4 --pty bash -i
hostname
echo "$SLURM_JOB_ID"

cd /home/hysun/reproductions/pi0
export PYTHONPATH="$PWD/third_party/libero"
export LIBERO_CONFIG_PATH="$PWD/examples/libero/.libero_config"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
unset MUJOCO_EGL_DEVICE_ID

curl --fail http://127.0.0.1:8000/healthz
```

两个终端的节点名与作业号应相同。健康检查返回 `OK` 后执行下一步。如果连接失败，先等待或检查服务端日志。这次 `srun --jobid ... --overlap` 使用已有作业，不申请第二张 GPU。

## 4. 终端 B 启动 20 回合评测

```bash
RUN=/home/hysun/runs/libero/pi05_base/job_${SLURM_JOB_ID}_20episodes
mkdir -p "$RUN/videos"
set -o pipefail

/home/hysun/reproductions/pi0/examples/libero/.venv/bin/python -u \
  /home/hysun/reproductions/pi0/examples/libero/main.py \
  --args.host 127.0.0.1 --args.port 8000 \
  --args.task-suite-name libero_spatial \
  --args.task-id 0 \
  --args.num-trials-per-task 20 \
  --args.seed 7 \
  --args.video-out-path "$RUN/videos" \
  2>&1 | tee "$RUN/eval.log"
```

一次启动会顺序完成 20 回合。默认每 5 步向服务端请求新动作，动作块长度 10；每个 Spatial 回合的模型控制步数上限 220，前面还有 10 步等待物体稳定。

结果目录为 `/home/hysun/runs/libero/pi05_base/job_<真实作业号>_20episodes/`，包含：

- `server.log`：服务端加载记录与推理日志。
- `eval.log`：每回合结果、成功次数、总成功率。
- `videos/`：文件名含 `episode_001` 至 `episode_020` 的视频。

完整结束时检查 `Total episodes: 20` 与 `Total success rate: ...`。如果出现 `Evaluation aborted` 或提前结束，说明此次没有完整完成 20 回合，应先查看错误。上次出现的 EGL 析构清理异常发生在统计输出之后，本次也需要结合异常出现位置判断。

不要将同一输出目录用于重跑另一批 20 回合，否则同编号文件仍会覆盖；重新申请的作业号会自然产生新目录。同一作业内重跑时，应给客户端输出目录另加一个新后缀。

## 5. 完成后释放 GPU

评测客户端结束后，服务端及 Slurm 作业仍可能继续占用资源。在 HPC 登录终端执行，替换真实作业号：

```bash
scancel 123456
```

参考：项目中的两个入口和评测循环，以及桌面的 HPC GPU 资源与多终端使用指南。
