# 逐格独立预报 Niño3.4

**本轮的基本实验单位是一套只预测一个提前量、一个三个月目标季的完整网络。** 例如，提前 7 个月预报 DJF 和提前 8 个月预报 DJF 有各自的网络。输入月份相同而目标季不同的两格也各自训练。五个初值的预报等权平均，再计算跨年的逐格评分。详见[训练前约定](PLAN.md)。

![One complete network per lead, season, architecture and seed](../docs/cell-architecture.svg)

图例中 6 月为最后输入月，DJF 的中心是次年 1 月，故提前 7 个月。A、B、C 分别使用图中一条彩色支路，同时保留局地卷积路径和原始数据通路。参数按实数数目计。分格原则与 [Ham 等的训练方法](https://climate.fas.harvard.edu/sites/g/files/omnuum11466/files/climate/files/ham_etal_19.pdf#page=6)一致。

**已停在开发核查。** 目前只完成了独立训练、开发选型和所选零步迁移权重的签收。下方历史回报及 40 成员补充属于原定流程，均未执行。[核查结果](../results/ocean_cell/README.md) · [仅使用开发档案复现](../results/ocean_cell/AUDIT.md) · [未训练的结构讨论稿](DESIGN.md)

## 怎样抑制单格过拟合

每格有 2,919 条模式模拟样本，但开发期只有 70 个再分析拟合年份。把每月的海洋状态先压到 108 个保留位置的特征块，按月保留每块的三个状态、两个变化量和末月残差。不同架构只更换与局地卷积并行的第二支路。迁移时用较小的步长更新海洋特征提取层，允许整个网络停在预训练结果。一个架构的 264 格都采用同一个验证期选出的训练长度，格与格之间依然没有共用权重。这样避免用 23 个验证年份为每格单独挑选 36 种设置。

检查单成员在相同权重下的拟合与验证误差。表中 `fit_down_val_up` 表示同一预训练起点相对**前一个记录轮次**出现拟合改善、验证变差的成员格数，分母为 1,320。`fit_down_val_up_from_zero` 的参照为未迁移的权重。单成员方差与五成员集合误差分开报告。选定轮次的作用限于控制模型选择，无法保证消除过拟合。

## 执行顺序

所有命令从仓库根目录运行。用受控的新目录保存每次运行，设置 CPU 线程数为一。数据和权重留在服务器。使用现有的原始资料及已审查的 Hu 和 Ham 历史预报作参照。`BASE` 为具备原始审查清单的[首次海洋实验](../ocean/README.md)运行目录。对照只在历史回报环节使用。以下环境变量仅作命令示例。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
RUN=runs/cells-new
BASE=runs/ocean-baseline
python -B -m ocean_cell.contract --root "$RUN" --data data
```

每个 `stage` 的逻辑分片为 `i=0,...,329`。提交前查各队列可用的物理节点。把多个分片合成批次，按节点分配给不同队列，并限制单节点工作进程数。提交后检查落点。以下为批次内部单个分片的调用方法。分片在同一进程依次处理 12 个目标季。每季重置初始化、打乱和随机失活所用的种子。先完成全部 `develop`，在独立复核和签收之后才运行 `refit`。恢复失败分片时只对相应分片追加 `--resume`。

```bash
set -- A B C
shift $((i % 3))
python -B -m ocean_cell.training "$stage" --root "$RUN" --data data \
  --model "$1" --lead "$((2+(i/3)%22))" --seed "$((42+i/66))" --threads 1
```

开发完成后，在重新拟合之前固定选型。使用验证期的平均逐格集合 RMSE，打印唯一主架构和各架构轮次。保存全部 108 行，不按历史分数重新选择。

```bash
python -B -m ocean_cell.select --root "$RUN" --data data
python -B -m validation.replay_cell --stage selection --root "$RUN" --data data
```

全部 `refit` 完成后，冻结模型并核对参照与日期。用已签收的主架构运行统计，不经任何逐格择优步骤。预报文件只保留在执行环境。`scores` 复用上轮验证过的统计程序，指标由预报数组计算，与训练是否共用权重无关。`scores/seeds*.csv` 的初值序号 0–4 对应实际种子 42–46。

```bash
python -B -m ocean_cell.evaluate freeze --root "$RUN" --baseline "$BASE"
python -B -m ocean_cell.evaluate predict --root "$RUN" --baseline "$BASE" \
  --data data --ham third_party/DL_ENSO --threads 1
primary=$(python -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["primary"])' "$RUN/selection.json")
python -B -m ocean_memory.metrics --pred "$RUN/eval/predictions.npz" \
  --primary "$primary" --out "$RUN/scores"
python -B -m validation.replay_cell --stage final --root "$RUN" --baseline "$BASE" \
  --data data --ham third_party/DL_ENSO --threads 1
python -B -m ocean_cell.report --root "$RUN" --out "$RUN/details"
```

历史回报的评分单元是一个给定提前量、给定目标季的 34 年序列。所有汇总都先逐格评分、后对格等权平均。相关系数未定义或任一项打平都不能计作双优。配对重抽在所有提前量、季节、模型上采用同一组目标首年。三个月目标季有重叠，264 格不能当作 264 份独立观测。

## 补充检查的范围

2026-12-28 UTC 开发仍在运行、尚未汇总验证成绩时确定。考虑到逐格独立后单网的初值波动，以及 Ham 参照使用 40 个成员，固定一项不参与晋级的检查。

- 只对按上述规则选中的主架构，完全沿用其轮次、输入和容量，逐格追加初值 47–81。包含原有五个初值后等权平均共 40 个成员。不给其他架构补选机会，也不按结果剔除成员。
- 在提前 2、13、23 个月的 12 个目标季重建初值 42 的预训练和全量迁移权重，须逐张量一致。这 36 套复本不参与集合。追加的 9,240 套模型不接触历史回报，封存后才统一计算预报。
- 报告一次完整 40 成员的误差、相关和双优覆盖，并按初值顺序分成八组各五成员，显示初始化带来的波动。与五成员主结果的差异只衡量本架构增加集合成员数的效果。Ham 混合了多种网络宽度，等成员数仍不等于等计算量或等集合多样性。
- 五成员正式验收独立保留。补充成绩不能更换主架构、追认晋级或触发下一阶段。

## 把分片合并为少数计算作业

[批量执行器](../scripts/cell_batch.py)只在已经分配的 Slurm 单节点作业内运行。在多个可用队列中选择不同节点，每个节点一次提交一个批量作业，使用一项任务和明确指定的 CPU 数。按节点负载减少并发，避免每个分片分别排队。预先核对 CPU 数值内核，在本次合成测试中，不同处理器的单线程训练也能造成末位差异。要求逐位重建权重的训练使用已通过一致性检查的节点。

把每个阶段的工作进程按 0 开始连续编号。每个批次传入自己的首编号、进程数和该阶段的总进程数。各批次的编号区间不重叠，合起来覆盖所有编号。每个进程顺序执行多组任务。程序把每个进程的数值计算和张量运算限制为单线程，仍为每格独立创建网络和优化器。例如两批各四进程时，分别取 `FIRST=0` 和 `FIRST=4`，两批均设置 `WORKERS=4`、`TOTAL=8`。各阶段和分区的实际进程数按可用资源调整。只有在核对失败的编号区间后才能用相同分配和 `--resume` 恢复。

```bash
SELECTION=$(cat "$RUN/selection.sha256")
python -B -m scripts.cell_batch refit --root "$RUN" --data data \
  --selection "$SELECTION" --first-slot "$FIRST" --workers "$WORKERS" --total-slots "$TOTAL"
```

补充检查在正式重训完成后另设同级新目录。先独立重建三个时效的复本，再按固定初值范围运行其余分片。补充程序只读取正式模型，不能更新它们。复本差异会阻止补充核查通过。完成全部追加训练后冻结，且须正式预测已完成才能为补充模型生成预报。

```bash
MORE=runs/cells-new-members
python -B -m scripts.cell_members init --root "$RUN" --out "$MORE"
LOCK=$(cat "$MORE/lock.sha256")
# Run once per allocation. Use separate slot plans for copy (3 shards) and extra (770).
python -B -m scripts.cell_batch "$stage" --root "$RUN" --out "$MORE" --data data \
  --selection "$SELECTION" --lock "$LOCK" --first-slot "$FIRST" \
  --workers "$WORKERS" --total-slots "$TOTAL"
python -B -m scripts.cell_members freeze --root "$RUN" --out "$MORE"
python -B -m scripts.cell_members predict --root "$RUN" --out "$MORE" --data data --threads 1
python -B -m validation.replay_cell_members --root "$RUN" --out "$MORE" --data data --threads 1
python -B -m scripts.score_cell_members --root "$RUN" --out "$MORE"
```

## 如何检查新网络保留了哪些海洋信号

这些检查在本轮开发结束前写定，仅解释冻结后的 A、B、C。结果不参与选型。全部使用同一历史时段和同一对海洋场。预测时不增加任何输入。沿用[赤道热储量与再分布的物理定义](../ocean/PHYSICS.md)。两种海温结构分开考虑，动机来自[赤道太平洋暖水体积变化的观测](https://www.pmel.noaa.gov/pubs/outstand/mein2119/summary.shtml)。T300a 为上层平均温度，并非暖水体积。

**自然年份。** 在每一格的 34 个年份内，用最后一个输入月的三项粗格海温代理作描述性回归。分别为 Niño3.4 海区 SSTa（S），赤道太平洋 5°S–5°N、120°E–80°W 的 T300a 面积均值（H），同一海域内投影到面积加权零均值、单位均方根的西暖东冷形状的 T300a（Z）。分界取 160°W，分界线归东侧。只按湿格和纬度余弦加权。对未来实况或集合预报分别拟合常数、S、H、Z，观察相同海表和另一热状态条件下，每升高 1 ℃ 的 H 或 Z 对应多大的目标温差。记录三项斜率。所有回归只用于描述历史联系，绝不把回归拟合值当作预报。

**同一模型中的小扰动。** SSTa 完全不变，仅将输入三个月的 T300a 一起加减 0.2 ℃ 乘给定空间形状。H 使用均匀形状，Z 使用西暖东冷形状，后者保持海区平均温度不变。中心差商为正负扰动预报之差除以 0.4 ℃。分时效报告平均响应。`unanimous` 表示同一格五个成员各自的跨年平均响应严格同号。它只度量初值间的方向一致性。控制两项代理后的历史斜率仍可能混入其他信号，人工扰动亦可能离开自然样本的分布。两者不能互作因果估计。

**冷暖初态。** 最后输入月粗格海表代理至少 +0.5 ℃ 为暖初态，至多 −0.5 ℃ 为冷初态。这是起报海温分组。只在两种状态均至少有三个年份的格做描述性比较。`paired` 表示两组使用相同的提前量和目标季。两组年份互不相同，分别报告格数和样本计数。计数包含重复起报或跨季重叠，不能当作独立事件样本量。对照 Ham、Hu 只有已存预报，不对它们声称权重扰动结果。

**预期与解释。** 如果新网络保留了可预报的上层热状态差异，有稳定正联系的时效应在集合预报中保留同方向的温差，且人工统一增温应产生可辨识的一致响应。若振幅偏小，检查剩余误差的来源。对单格而言，去除均值偏差后，在正相关且只做线性缩放的前提下，均方误差最小所对应的预报标准差是实况标准差乘相关系数。因而标准差比小于 1 本身不等于过拟合或信息丢失。进一步区分偏差平方、振幅项和未相关项的贡献，详见 `scores/bands.csv`。任何分组结果均不能替代全表验收。

正式签收完成后，按下列顺序运行诊断、独立重放与绘图。作图只用汇总表。

```bash
python -B -m ocean_cell.physics --root "$RUN" --baseline "$BASE" --data data
python -B -m validation.replay_cell_physics --root "$RUN" --data data
python -B -m scripts.plot_cell --root "$RUN" --out "$RUN/figures"
```
