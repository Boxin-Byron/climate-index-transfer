# 从月度向量到时空网格

图中上排为已运行的逐格 FNO + Transformer，下排仅为纯海洋架构设想。下排未训练，当前没有该架构的预报结果或达标结论。中间的双竖线表示沿通道拼接。

![输入相同的三个月海温距平时，跨月交互发生在哪里](../../../docs/figures/ocean_comparison.png)

## 跨月交互发生在哪里

[已运行模型的逐层图](../../../docs/figures/fno_baseline.png)对应 [SeasonalForecaster](../../../models/factorial.py) 的三个月 FNO 与 Transformer 组合。每一个提前量和目标季独立训练。每月先经过共享权重的 FNO，再经 4 × 4 均值池化和 864 至 32 维投影。时间注意力可以同时使用三个月的信息，接收的张量中已没有显式的空间位置轴。读出最后一个更新后的月度向量，得到一个标量。[随机失活变体](../../../models/lead_controls.py)只在时间模块前、标量读出前各加一处 30% 训练期随机失活。两者均为 75,155 个实数参数当量。

[候选设计的逐层图](../../../docs/figures/ocean_blueprint.png)展示局地卷积与频谱特征按月逐格融合的思路。原场与窗口内月差在重排前并入。每四格的特征重排为 80 个通道，每月有 432 个空间位置。轴向注意力沿时间、经度、纬度交互，再按 22 个提前量读取预测。重排可逆，注意力的空间分辨率仍为块级。前端、压缩时机和多时效读出都改变了，需分开检验其贡献。[既有共享网络](../../../models/horizon.py)和这两种结构均有区别。

## 历史回报的覆盖范围

从已发布的[逐格](../grid/cells.csv)、[训练时长](../duration/cells.csv)和[共享网络](../horizon/godas_cells.csv)汇总表计算[覆盖统计](coverage.csv)，并记录[来源及一致性核验](audit.json)。没有训练新模型。以 Ham 作者 40 成员存档为参照，在相同首年、提前量和目标季内，同时满足相关更高且 RMSE 更低才记一次胜出。按时效或季节计算时先对另一维分别等权平均两项指标，再比较。

| 历史模型 | 提前量 | 双指标同时胜出的格数 | 胜出的提前量 | 胜出的目标季 |
|---|---|---:|---:|---:|
| 逐格 FNO，预训练 24 轮 | 2–23 月 | 32 / 264 | 3 / 22 | 0 / 12 |
| 同一模型，仅取长时效 | 13–23 月 | 2 / 132 | 0 / 11 | 0 / 12 |
| 逐格 FNO，预训练 8 轮 | 13–23 月 | 28 / 132 | 0 / 11 | 3 / 12 |
| 逐格 FNO，预训练 8 轮加随机失活 | 13–23 月 | 40 / 132 | 0 / 11 | 5 / 12 |

1984–2017 年按目标季首年标记。提前 1 个月的历史目标是两个月平均，不计入主表。比较使用历史三种子集合与作者存档，训练方法和集合规模不同。相邻格共享年份与月份，胜出数衡量覆盖范围，不能用于独立二项检验。训练时长实验仅覆盖 132 格，不能补齐成全矩阵。覆盖脚本中的门槛供方案讨论，任何状态都不构成正式验收。参见[过拟合、信息读出与季节差异](../../../docs/long-lead-findings.md)。

## 复核

在仓库根目录运行，使用全新的输出目录。三张图只需 Matplotlib。覆盖统计只读仓库的公开汇总表。

```bash
python -B scripts/plot_fno_baseline.py --out runs/fig-baseline
python -B scripts/plot_ocean_comparison.py --out runs/fig-comparison
python -B scripts/plot_ocean_blueprint.py --out runs/fig-blueprint
python -B scripts/phase0_coverage.py --root results/nino34 --out runs/history-coverage
python -B -m unittest discover -s tests -p 'test_phase0*.py'
```

[输入窗口检查](../../../validation/phase0_windows.py)是单独的只读归档工具，包含旧划分和多种窗长的边界测试。默认示例折不能代替未来实验的正式划分。真实场的核验只在计算服务器进行。
