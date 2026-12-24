# 复现流程

## 轻量复核

在干净检出中，从仓库根目录执行 README 的标准库测试。模型测试使用 PyTorch CPU，独立于下载逻辑。

```bash
python -m unittest discover -s tests -v
python replication/check_defense_numbers.py
python indices/test_indices.py
python -m unittest discover -s models -p test_train.py -v
python scripts/plot_pilot.py
```

第二、三条需要 NumPy 和 SciPy。最后一条另需 Matplotlib，重新生成结果图。未设置 `ENSO_DATA` 时，涉及原始资料的两个模型测试会跳过。完整复核中期公开预测还需运行 `git submodule update --init third_party/DL_ENSO`。早期 Windows 环境记录在 [environments/legacy-windows](../environments/legacy-windows/)。

## 在 Linux 集群从头运行

首轮实际环境为 Python 3.9.12、NumPy 1.21.5、SciPy 1.7.3 和 PyTorch 2.6.0+cpu。见[环境记录](../environments/cluster.txt)。使用独立环境，不更改系统包。脚本用 Slurm 调度，分区名称应与目标集群匹配。请在独立的新工作目录准备，避免与现有运行重名。数据仅在服务器下载。以下命令给出原实验环境的安装示例。

```bash
mkdir -p logs data runs
python3.9 -m venv .venv
source .venv/bin/activate
export PIP_CONFIG_FILE=/dev/null
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy PIP_PROXY
export NO_PROXY='*' no_proxy='*'
python -m pip install -r environments/cluster.txt
python -m pip install 'torch==2.6.0+cpu' --index-url https://download.pytorch.org/whl/cpu
python scripts/get_data.py --external
```

网络设置只用于当前下载 shell。另开登录会话执行其余步骤。已有 8 份 NetCDF 及 4 份外部资料时可省略下载。外部产品按月更新，需按[清单](data.md)复核。先在计算节点运行以下核验。

```bash
source .venv/bin/activate
ENSO_DATA="$PWD/data" python -B -m unittest discover -s models -p test_train.py -v
python indices/test_indices.py
```

在登录节点提交下列脚本。逐步确认日志末尾出现成功标记，再进行下一步。

| 命令 | 成功标记与产物 |
|---|---|
| `sbatch scripts/prepare.sh` | `PREP_COMPLETE`，校验原始资料、独立审查时间轴，完成 8 行快检并生成 12 个标签数组 |
| `sbatch scripts/run.sh` | 18 个数组任务都出现 `RUN_COMPLETE`。单项 4 核、8 GiB，最多同时 2 项。每次生成 3 份权重及逐年预测 |
| `sbatch scripts/evaluate.sh` | `EVALUATION_COMPLETE`，在 `runs/evaluation-作业号/` 生成 6 张汇总表以及保留在服务器的配对预测 |
| `sbatch scripts/control.sh` | `CONTROL_COMPLETE`，使用首轮预训练权重，按 SODA 时间划分选择轮数，结果进入 `runs/control-作业号/` |

不在已有输出目录中覆盖运行。评估器按已训练的代码摘要核对版本，请使用与权重匹配的 `models/train.py` 和 `models/windows.py`。重演还可用 `python indices/check_labels.py --data data --labels targets` 验证重建标签。新任务应另建运行目录并同步修改评估器读取位置。

## 结果解释

脚本的单种子 `summary.csv` 包含所有可用季节，代理标签最后一年的末两季缺失。论文比较使用 `scripts/evaluate.py` 的共同完整年份与预测集合。三个种子等权。岭回归只用 SODA，输入含两个变量的四个区域指数、各三个月，共 24 个特征，逐季在训练集标准化，MSE 加 0.1 倍系数平方和，截距不惩罚。持续性使用最后三个输入月，均值基线为零距平。

[首轮汇总](../results/pilot/)中，`metrics.csv` 为季均结果，`by_season.csv` 和 `by_seed.csv` 可查分季与随机种子，`paired.csv` 为方法差，`winter.csv` 为强事件，`label_check.csv` 为外部标签核对。后者的 `post_r_vs_external` 才是预报对外部指数的相关。全部 RMSE 使用摄氏度。不同目标、年份或基准期的误差不作直接排序。
