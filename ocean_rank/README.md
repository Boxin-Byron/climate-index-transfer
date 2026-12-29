# 地理读出的通道秩与区内空间差异

[训练前约定](PLAN.md) · [补充诊断约定](WEST.md) · [第四轮参照](../ocean_geo/README.md) · [方法图](../docs/rank-architecture.svg)

三个架构在每个提前量、目标季、初值和读出宽度下单独训练。R2、R4 和 R8 分别指区域读出的秩上限为 2、4、8。第四轮的 R2 作为逐格配对参照，新增 R4 和 R8 各 3,960 个网络。三种宽度收到相同批次的三个月 SSTa、T300a。额外的通道方向允许不同海区使用不同的读出组合。八区平均始终会压缩地理块之间的差异，这两种限制可以分开检验。

![Geographic readout and frozen diagnostics](../docs/rank-architecture.svg)

## 如何解读三种比较

| 比较 | 固定量 | 改变量 | 能回答的问题 |
|---|---|---|---|
| R4 或 R8 减 R2 | 初始预报、训练样本与顺序、训练预算、选定轮次和地理分区 | 从头训练时允许的读出秩 | 放宽秩限制的端到端净收益。编码器也重新训练 |
| 同一网络截断后减截断前 | 冻结后的注意力状态、完整空间权重和截距 | 有效读出矩阵只保留前两个奇异方向 | 已学到的额外方向是否有用。正的 ΔRMSE 表示截断有损 |
| 加入西区反号矩后减加入前 | 不更改原网络。两侧均用相同 70 年拟合原始预报和西区贡献的系数 | 独立线性诊断增加一个区内对比 | 指定空间量能否超出已有两项控制量提供增量。负的 ΔRMSE 表示增量有利 |

**复现范围。** 公开仓库不包含原始温度场、权重、逐年预报或内部运行目录。可以在无资料环境运行合成检验，并用已发布的聚合表重画统计图。逐年重放需具备[数据档案](../docs/data.md)及第四轮完整已签收目录。七个参照摘要明确列于 [train.py](train.py)。该实现严格绑定参照运行的源码、环境和档案，其他重新训练的版本不能直接替换这些证据。

## 训练与内层重放

以下为仓库根目录下的 Bash 命令。真实计算在 Slurm 分配内执行，每节点一个合批监督进程、每工作进程单线程。提交前检查各队列、实际节点和可用资源，多个合批分散到不同队列和物理节点。不要为每一个网络提交独立作业。使用实际已核验的 Python 环境与对应的目录。示例变量在不同分配中需要重新设置。

```bash
set -eu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
RUN=runs/rank-example
PREVIOUS=runs/geo-example
work=(--root "$RUN" --previous "$PREVIOUS")
python -B -m unittest discover -s tests -p 'test_*rank*.py'
python -B -m ocean_rank.train init "${work[@]}" --data data
```

先在两个队列分别用 `GROUP=0` 和 `GROUP=1` 各运行一次。每次复现 R2 的 A、B、C 在提前 13 月、DJF、初值 42 的第 1、4 轮参数，必须逐张量相等。

```bash
python -B -m ocean_rank.train control "${work[@]}" --data data --group "$GROUP"
```

确认两组成功后，把 `PART` 依次置为 0、1、2、3，在四个分配内各运行一次。工作进程数不超过所分配 CPU 数。训练阶段每分片 1,980 个网络。中断恢复只对原分片添加 `--resume`，已签收的选择不允许再训练。

```bash
python -B -m ocean_rank.train fit "${work[@]}" --data data --workers 12 \
  --part "$PART" --parts 4 --protocol "$(cat "$RUN/protocol.sha256")"
```

全部成功后以下每步只执行一次，前一步签收成功再启动下一步。`freeze` 只登记已固定的轮次和工件，并不按本轮分数重新筛选。独立验证器从原始月份和模型重建 15,840 份检查点的内层预报。

```bash
python -B -m ocean_rank.train freeze "${work[@]}"
python -B -m validation.replay_rank_inner "${work[@]}" --data data --workers 8
python -B -m ocean_rank.learning "${work[@]}"
python -B -m validation.check_rank_learning "${work[@]}"
```

## 外层重放和评分

先封存内层验证结果。再以相同的四个 `PART` 合批预报，每分片 990 个任务，每个任务包含三种宽度。与冻结 R2 比对预报、持续性、分支干预和热扰动。全部完成后再进入 `close`。

```bash
python -B -m ocean_rank.evaluate run "${work[@]}" --data data --workers 6 --part "$PART" --parts 4
```

```bash
python -B -m ocean_rank.evaluate close "${work[@]}"
python -B -m validation.replay_rank_outer "${work[@]}" --data data --workers 8
python -B -m ocean_rank.report "${work[@]}"
python -B -m validation.check_rank_scores "${work[@]}" --data data
```

[西区反号矩诊断](west.py)在主试验外层重放通过后独立进行。先拟合并单独核验 70 年的全部系数与输入，然后才用它们预报 23 个开发年。四个命令各执行一次。

```bash
python -B -m ocean_rank.west fit "${work[@]}" --data data --workers 8
python -B -m validation.check_rank_west fit "${work[@]}" --data data --workers 8
python -B -m ocean_rank.west score "${work[@]}" --data data --workers 8
python -B -m validation.check_rank_west score "${work[@]}" --data data --workers 8
```

[主统计](report.py)使用年份重复次数加权计算区间。[独立核验](../validation/check_rank_scores.py)按原始年索引直接重抽。[西区复核](../validation/check_rank_west.py)用独立奇异值分解核对最小二乘系数和拟合预报，再通过已封存的系数重算全部行。正式统计与独立统计均使用 10,000 次同步循环三年块抽样，先在每格逐年集合，再在该格算误差和相关，最后逐格等权。

### 从汇总表重绘

使用 NumPy 和 Matplotlib。在有已签收结果的服务器上可将根目录换成 `"$RUN"`。输出目录中不得有同名图，避免覆盖。

```bash
python -B -m scripts.plot_rank --root results/ocean_rank --out runs/rank-figures
```

## 事后诊断的复现

以下检查是在主比较完成后追加。它们只使用已选定的逐格权重和开发年份。没有训练新候选或改变主要检验。

[末输入月](origin.py)按距目标中心月的距离重排每一格预报。独立核查从[前轮月份审计表](../results/ocean_cell/data_audit/calendar.csv)反查日期，从签收记录复算三个时段。每个时期单独以 20261228 为随机种子，按同一时期全体预报共同的目标首年序列抽取三年块。普通 95% 区间只作描述，不校正看图后选择月份的影响。

[均值分解](OFFSETS.md)要求末输入月检查完成。保持湿掩码和月份不动，逐个冻结模型计算两类距平分别置零的四组响应，验证原始全场预报。禁止用不同时段分别调参。

```bash
python -B -m ocean_rank.origin "${work[@]}"
python -B -m validation.check_rank_origin "${work[@]}" --data data
python -B -m ocean_rank.offsets "${work[@]}" --data data --workers 8
python -B -m validation.check_rank_offsets "${work[@]}" --data data --workers 8
```

末输入月图和跨时期均值图仅依赖公开汇总表，可在仓库根目录离线绘制。

```bash
python -B -m scripts.plot_rank_origin --root results/ocean_rank --out runs/rank-figures
python -B -m scripts.plot_rank_offsets --root results/ocean_rank --out runs/rank-figures
```
