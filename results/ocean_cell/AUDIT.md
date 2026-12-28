# 开发核查复现记录

## 范围与来源

[本轮约定](../../ocean_cell/PLAN.md)在模型训练前确定。[独立训练实现](https://github.com/Boxin-Byron/climate-index-transfer/commit/c623f90431b9b1701d466baa3bdb0fd4a9a56aff)及[开发选型](https://github.com/Boxin-Byron/climate-index-transfer/commit/a7ab4d8137388cb780b68465909c1208cd319810)均已归档。核查复用首次开发已经保存的预报与权重。没有重新训练，未读取 GODAS 或旧模型的逐年预报。引用首轮仅使用公开的 SODA 开发表。

| 核查对象 | 实际记录 |
|:--|:--|
| 开发训练 | 3 × 22 × 12 × 5 = 3,960 条链，330 个逻辑分片，全部成功。训练墙钟时间 6 小时 41 分 58 秒，调度器累计分配约 448.74 核时 |
| 选择 | 独立复算 108 行开发成绩及 48 行预训练损失。三组均选预训练首轮、零迁移。对应 3,960 套权重逐张量核对通过，没有更新 |
| 输入和标签 | 3 份划分各 264 个时效与目标季组合。21 个模式成员和两个单成员再分析划分各查首尾年份原档，合计 12,144 次 |
| 分支重放 | 7,920 套预训练权重，每套 23 个年份，1 个基准和 4 个错移。共 910,800 个输出，未错移的预报与原档最大绝对差为 4.77 × 10⁻⁷ ℃，上限为 10⁻⁴ ℃ |
| 分支更新 | 每组每轮次的 1,320 份第二支路参数都与对应初始张量有别。不能从参数变化量推断贡献比例 |
| 复算和复审 | 数据、误差、特征错移、时效差值和图表均由不同的子代理或主会话分别实现和独立审查。复核覆盖前向通路、逐格汇总、留一成员和同步年份重抽。合成数据测试与实际预报结果分别记录 |

受控环境使用 Python 3.9.12、PyTorch 2.6.0 CPU 和 NumPy 1.21.5，训练与重放均为单线程。单线程并不保证不同 CPU 指令集逐位一致。后续小任务合批，按可用物理节点和队列分配，核对实际落点。见[运行说明](../../ocean_cell/README.md)。

| 核查清单 | SHA-256 |
|:--|:--|
| 训练协议 | `0a4daba29bafa777232e6ca0fd1970996a30f295a1b142afbc68ef3ff8e2a4a3` |
| 开发选择 | `d0db073f8189f6f30c6471e3151cc38f00eb4c8e120cb75c510ccb86802e758c` |
| 零步迁移权重 | `a734b148eef65847b133a961fef6b5cbeed0f5bfc4a582169f9921acb06a686e` |
| 分支扰动记录 | `8931a223084043710ad27c27f1fab6bae75fda71a3dac2825ea176de2ebd8093` |

以上摘要用于在受控执行环境中核对清单一致性。为遵守项目的数据边界，输入、逐年预报、权重、日志以及含执行位置的清单都留在服务器。

## 无训练复现

在仓库根目录执行。`RUN` 指本轮已经签收的开发目录。每个分析输出到自己的新目录。代码只读签收资料，单独写诊断。四个分析任务可以分别在计算节点上运行。后面的绘图需要先完成分支和误差核查。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m validation.cell_data_review --root "$RUN" --data data --out "$RUN/data_audit"
python -B -m validation.cell_dev_errors --root "$RUN" --out "$RUN/error_audit"
python -B -m validation.cell_transfer_bands --root "$RUN" --out "$RUN/transfer_audit"
python -B -m validation.cell_branches --root "$RUN" --data data --out "$RUN/branch_audit"
python -B -m scripts.plot_cell_audit --root "$RUN" --out "$RUN/audit_figures"
```

公开读者无需数据即可用标准库复算公开汇总和分段差值。第二条命令需要 NumPy 和 Matplotlib，只从公开表重绘两张图。重绘位置需为新目录。

```bash
python -B -m unittest discover -s tests -p 'test_cell_audit_release.py' -v
python -B -m scripts.plot_cell_audit --root results/ocean_cell --out audit-plots
```

## 读表要点

- `data_audit/` 给出时间窗口、区域海温代理和误差。季节编号是三个月目标季的首月。DJF 按 12 月的年份记。零错移检查只比较七个错移窗口都有可用输入的年份，各错移量使用同样的年份。
- `error_audit/settings.csv` 共 432 行，含 108 个全表结果及 3 个解释用的时效段。相对每个模型的 1 + 0 计算变化。分解的是每格误差，不能直接把全表平均相关和平均振幅代入公式。`cells.csv` 只展开五组代表性设置。成员误差相关的每格值取五个初值的十个两两组合均值。
- `branch_audit/` 的 `patch_raw` 是进入块合并层的原场与静态湿格标志。`fusion_raw`、`fusion_local`、`fusion_special` 分别是进入逐点融合层的原场、共同 CNN、各架构第二支路。先对每格五个预报取均值，再跨年算变化幅度和误差。图中的倍数为两种格均 RMS 之比。它不代表相同倍数的误差改善。SODA 湿格固定，所以移动标志不会改变其内容。
- `transfer_audit/effects.csv` 共 45 行。每个模型有三组起止训练设置，列出三个互斥时效段和全表的汇总以及短期减长期的变化差。`short-long` 的 192 指 60 + 132 个参与计算的格，两段先分别平均，再相减。区间在 23 个目标首年上做 10,000 次同步三年循环块重抽，随机种子 20261228。留一成员严格配对。95% 为逐项百分位区间，未校正多重选择，未覆盖资料系统误差或对验证期反复开发的影响。
- 本轮训练后只保留各迁移停点的预测，分支级重放只能考察已存的预训练快照。全部分析在看到选型后追加。没有据此拼接新的模型或重算首轮选择。

[返回开发核查结果](README.md)
