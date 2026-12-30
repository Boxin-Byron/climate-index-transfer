# 第六轮的复现和验收

[研究问题](DIAGNOSIS.md) · [训练前方案](PLAN.md) · [结构图](../docs/shift-architecture.svg)

仓库仅发布代码与评分汇总。持有温度场和实验归档的研究人员在已核验的计算节点环境中复现年度结果。未取得档案时可以用合成场测试程序，或复核公开表之间的数值关系。真实资料、单年预报、模型和收据均不放入版本库。

## 依赖和边界

沿用[第四轮地理模型](../ocean_geo/README.md)和[第五轮 R4](../ocean_rank/README.md)的 CPU 环境、原始文件与完整签收目录。算法严格绑定原始实验的源码、运行版本和工件指纹，不能把其他训练结果冒充原对照。所用资料及时间窗口见[数据说明](../docs/data.md)。本轮不要求新资料。

以下为仓库根目录下的 Bash 命令。每个新分配都要设置相同变量，替换为对应的档案路径。命令不负责提交作业。运行前检查可用节点与队列，每个节点一个监督进程，单线程工作进程数不超过 Slurm 分配。并行分片分散到不同队列和实际节点，不提交逐格小作业。

```bash
set -eu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
RUN=runs/shift-example
GEO=runs/geo-example
RANK=runs/rank-example
base=(--root "$RUN" --previous "$GEO")
all=("${base[@]}" --reference "$RANK")
python -B -m unittest discover -s tests -p 'test_*shift*.py'
```

以下命令从已公开表格生成[热扰动](../results/ocean_shift/figures/thermal.png)和[删年图](../results/ocean_shift/figures/omissions.png)，核对补充表格。绘图前保证输出目录中没有同名文件。

```bash
python -B -m scripts.plot_shift_physics --root results/ocean_shift --out runs/shift-plots
python -B -m unittest discover -s tests -p "test_shift_physics_release.py"
```

## 冻结权重的交互诊断

[交互检验](COUPLING.md)在阅读主比较后专门检验赤道热状态与空间差异的非线性交互。先完成主评分及独立验收。下列两步分别用生产和独立程序从同一批冻结权重计算，不产生新模型。

```bash
python -B -m ocean_shift.coupling "${all[@]}" --data data --workers 8
python -B -m validation.replay_shift_coupling "${all[@]}" --data data --workers 8
```

主试验图与公开表的一致性可在本机检查。绘图需要 Matplotlib 和 NumPy，表格交叉核对仅用 Python 标准库。

```bash
python -B -m scripts.plot_shift_results --root results/ocean_shift --out runs/shift-plots
python -B -m unittest discover -s tests -p "test_shift_release.py"
```

[完整结果](../results/ocean_shift/README.md) · [表格说明及签收摘要](../results/ocean_shift/AUDIT.md)

## 主评分验收后的补充诊断

[敏感性方案](SENSITIVITY.md)在主评分读取前记录。以下三对命令都依赖主评分独立签收，分别核查目标年代抽样、重新计算时期平均图、同一留出折模型在两类资料上的变化。只需已有资料与网络。每对先生成，后独立复核。如并行，分别使用不同的空闲节点和队列。

```bash
python -B -m ocean_shift.uncertainty "${all[@]}"
python -B -m validation.check_shift_uncertainty "${all[@]}" --data data

python -B -m ocean_shift.omissions "${all[@]}" --data data --workers 8
python -B -m validation.replay_shift_omissions "${all[@]}" --data data --workers 8

python -B -m ocean_shift.analogs "${all[@]}" --data data
python -B -m validation.check_shift_analogs "${all[@]}" --data data
```

## 先导诊断

前两项只用原资料和地理档案，核查湿掩码、窗口、变量与代理标签的对齐。后两项向上轮 R4 输入逐格合成的反事实图，独立重放全部组合并以 120 个置换次序重新分配跨期均值变化。

```bash
python -B -m ocean_shift.profile "${base[@]}" --data data
python -B -m validation.check_shift_profile "${base[@]}" --data data
python -B -m ocean_shift.drift "${all[@]}" --data data --workers 8
python -B -m validation.replay_shift_drift "${all[@]}" --data data --workers 8
```

## 冻结设计和训练

先验收已有资料和模型，再在两个不同队列中分别设 `COPY=0` 与 `COPY=1` 执行一次控制。各自复现三个基准模型的第 1、4 轮权重。入口只读原参照，主试验独立创建训练目录。

```bash
python -B -m ocean_shift.experiment init "${all[@]}"
python -B -m ocean_shift.experiment control "${all[@]}" --data data --copy "$COPY"
```

以下每个分片运行一次，四个分配的 `PART` 分别为 0、1、2、3。各分片内两组顺序执行。工作进程数 `WORKERS` 依现场分配设置。中断后在同一个分片的同一组增加 `--resume`，校验已成功单元，留存异常记录。冻结之后禁止继续写入模型。

```bash
for group in main members
do
  python -B -m ocean_shift.experiment fit "${base[@]}" --data data \
    --design "$(cat "$RUN/design.sha256")" --group "$group" \
    --workers "$WORKERS" --part "$PART" --parts 4
done
```

四个分片都通过后，封存 5,040 份训练单元，再独立核查输入、初值、抽样与权重。另外重跑规定的 21 条优化轨迹，验证训练记录和 42 份状态。

```bash
python -B -m ocean_shift.experiment freeze --root "$RUN"
python -B -m validation.check_shift_fit "${all[@]}" --data data --workers 8
python -B -m ocean_shift.repeat "${base[@]}" --data data --workers 6
```

## 冻结预报、独立复算与汇总

先运行四个预报分片，全部通过后只运行一次关闭命令。独立验证器使用独立的输入月份、区域分解和三条完整前向路径，复核未增强的 CMIP5 成员、SODA 三个开发时期、热状态与年份扰动的预报。

```bash
python -B -m ocean_shift.predict run "${all[@]}" --data data --workers "$WORKERS" --part "$PART" --parts 4
```

```bash
python -B -m ocean_shift.predict close "${all[@]}"
```

同样分四片独立重放，全部通过后合并验收，最后一次性评分。分别从逐年权重和显式抽样年份计算区间。

```bash
python -B -m validation.replay_shift_forecasts run "${all[@]}" --data data --workers 8 --part "$PART" --parts 4
```

```bash
python -B -m validation.replay_shift_forecasts close "${all[@]}"
python -B -m ocean_shift.report "${all[@]}"
python -B -m validation.check_shift_scores "${all[@]}" --data data
```

单独运行以下程序核查三个架构的扰动与抽样相同，并从已经独立复算的输入能量得到分区强度。在相同训练成员、时效、目标季和初值上仅计一次。将每轮第一帧在对应区域所有有效点的扰动平方先平均再开方，不重复加权三种架构。未改动的训练样本也计入分母。

```bash
python -B -m ocean_shift.exposure "${all[@]}"
```

以下绘图仅使用公开的汇总表，输出目录中不得有同名图。

```bash
python -B -m scripts.plot_shift_drift --root results/ocean_shift --out runs/shift-plots
```
