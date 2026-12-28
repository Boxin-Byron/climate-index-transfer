# 逐格独立预报 Niño3.4

**本轮的基本实验单位是一套只预测一个提前量、一个三个月目标季的完整网络。** 例如，提前 7 个月预报 DJF 和提前 8 个月预报 DJF 有各自的网络。输入月份相同而目标季不同的两格也各自训练。五个初值的预报等权平均，再计算跨年的逐格评分。详见[训练前约定](PLAN.md)。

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

每个 `stage` 运行 330 个分片，取 `i=0,...,329`。分片在同一进程依次处理 12 个目标季。每季重置初始化、打乱和随机失活所用的种子。先完成全部 `develop`，在独立复核和签收之后才运行 `refit`。恢复失败分片时只对相应分片追加 `--resume`。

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
