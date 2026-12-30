# 第七轮复现与核验

[先导依据](PROBE.md) · [正式方案](PLAN.md) · [结构图](../docs/state-architecture.svg) · [资料](../docs/data.md)

![Forecast architecture](../docs/state-architecture.svg)

## 输入与环境

在归档计算环境上复现需要项目目录、[原始资料](../docs/data.md)中的 CMIP5 和 SODA，以及[已核验的地理数据协议](../ocean_geo/README.md)。源码、运行版本与上游协议的摘要会被核对。未提供年度数据、权重与签章文件的环境可以运行合成测试，不能仅据公开汇总还原逐年预报。原始来源及使用条款见 [NOTICE](../NOTICE.md)。

下列 Bash 命令均在仓库根目录下的计算节点执行。每个作业重新设定变量，使用已核验的 Python 环境。修改变量指向新输出目录和已有资料目录。单节点打包，采用单线程工作进程，按实际可用资源配置。每个长任务分片只占用一台物理节点，同一时刻的分片分布到不同队列。不要按模型、时效或季节逐个提交。

```bash
set -eu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
RUN=runs/state-example
GEO=runs/geo-example
base=(--root "$RUN" --previous "$GEO" --data data)
python -B -m unittest discover -s tests -p "test_*state*.py"
```

## 顺序

先导先运行并独立复算。只能用通过验收的资料及结果锁定当前试验。历史距平资料的版本与预处理限制在本轮继续有效。

```bash
python -B -m ocean_state.probe "${base[@]}"
python -B -m validation.check_state_probe "${base[@]}"
python -B -m ocean_state.training init "${base[@]}"
```

分四个分配，在每个分配上分别指定 PART 为 0、1、2、3 之一。WORKERS 不超过该作业的实际 CPU 核数及项目限制。在每个分片内顺序运行三组训练。若某组失败，只在未冻结时对该组原分片加上 `--resume`，先核验现有结果。

```bash
for group in main members inner
do
  python -B -m ocean_state.training fit "${base[@]}" --group "$group" \
    --design "$(cat "$RUN/design.sha256")" --workers "$WORKERS" --part "$PART" --parts 4
done
```

所有分片完整结束后，封存 9,000 个训练单元。再核查 58,320 份状态的文件与张量、训练输入统计、岭系数及样本支持。重复优化规定的 33 个网络，验证四轮损失和 66 份权重。后者复用同一训练程序，不能等同于独立重写训练器。两者都需先通过。

```bash
python -B -m ocean_state.training freeze "${base[@]}"
python -B -m validation.check_state_fit "${base[@]}" --workers 8
python -B -m ocean_state.training repeat "${base[@]}" --workers 6
```

预测时一个单元同时复用该格的输入，汇集三种架构、五个初值和各个组的独立网络输出。分四个分配运行，每个 PART 各一次。

```bash
python -B -m ocean_state.predict run "${base[@]}" --workers "$WORKERS" --part "$PART" --parts 4
```

全部完成后执行一次关闭命令。

```bash
python -B -m ocean_state.predict close "${base[@]}"
```

独立重放同样分成四份。每个分配在本节点有至少 8 核时可设 8 个进程。独立程序重建每个成员的湿面积投影、输入时序、扰动与预测，再核对归档。

```bash
python -B -m validation.replay_state_forecasts run "${base[@]}" --workers 8 --part "$PART" --parts 4
```

四份核验结束后仅执行一次关闭。生产评分与独立实现都先核对全部签章。正式数据仅在所有表格经核验后发布汇总。

```bash
python -B -m validation.replay_state_forecasts close "${base[@]}"
python -B -m ocean_state.report "${base[@]}"
python -B -m validation.check_state_scores "${base[@]}"
```

本轮的模型选择、可靠性估计和误差判定均已在训练前确定。任何其他设定应使用新目录，不能覆盖或续写已封存组。

独立评分通过后，可以在公开汇总上执行判据检查。只需要 Python 标准库。

```bash
python -B -m scripts.state_decision --root results/ocean_state
```

输出将主预测 W 的各项要求、有门组 VG 相对无门组 V 的交互证据、权重收缩和训练轮次诊断分别列出。内部六成员上的加权平方误差改善属于拟合性质，不能作为独立泛化证据。该工具只读汇总，不能代替原始验证。

绘图只读公开评分表，需要安装 Matplotlib 与 NumPy。输出包含按时效和季节的预报技巧、振幅与相关、残差权重、跨成员与跨年代误差，以及热状态交互与预报收益。绘图目录不能已有同名图。

```bash
python -B -m scripts.plot_state_results --root results/ocean_state --out runs/state-figures
```
