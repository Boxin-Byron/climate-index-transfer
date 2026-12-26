# 实验索引

先按研究问题选一行，再沿该行查方法、运行入口与汇总。历史实验保留原始模块名、结果路径及计算口径，以便封存校验和旧链接继续工作。新试验的逐年预报、原始资料和训练权重均留在服务器。

## 当前问题　时效和季节如何改变预报技巧

[研究结论与证据](long-lead-findings.md) · [研究设计](long-lead-design.md) · [文献与机制解释](interpretation.md) · [复现顺序](long-lead-run.md) · [共享模型结构图](../models/README.md)

| 问题 | 方法与输出 |
|---|---|
| 跨春损失和预报幅度是否相同 | [同窗季节比较与误差分解](../results/nino34/calendar/README.md) · [季节相似度与多重比较](../results/nino34/season_interaction/README.md) |
| 起报海温与热量还能否从时间表示读出 | [固定表示探针](../results/nino34/memory_probes/README.md) |
| 微调和预训练能否泛化 | [连续年代留段与训练曲线](../results/nino34/transfer_curve/README.md) · [模拟资料留出年份与成员](../results/nino34/member_holdout/README.md) |
| 网络结构与集合规模的作用 | [五种结构对照](../results/nino34/lead_controls/README.md) · [四格扩展至 40 个成员](../results/nino34/size_control/README.md) · [预训练长度和随机失活](../results/nino34/duration/README.md) |
| XRO 的月度系数、初值及跨组耦合 | [原版核对和基准](../results/nino34/xro/README.md) · [干预与灵敏度](../results/nino34/seasonal_dynamics/README.md) |
| 共享时效与软目标约束是否改进预报 | [九种多时效网络](../results/nino34/horizon/README.md) · [独立权重复核](../validation/replay_horizon.py) · [独立统计复核](../validation/audit_horizon_stats.py) |
| 动力预报怎样进入神经网络 | [输入状态与训练期约束](long-lead-design.md) · [预测时融合七组实验](../results/nino34/routed/README.md) · [受限微调结果](../results/nino34/anchored/README.md) · [统一更新次数](../results/nino34/matched_steps/README.md) |

## 前期问题　不同物理来源怎样联合预测 Niño3.4

**结果**　[联合模型与来源消融](../results/nino34/multimodal/README.md) · [时效和目标季矩阵](../results/nino34/grid/README.md) · [分季基准与同窗核查](../results/nino34/seasonal_residual/README.md)

| 问题 | 设计与入口 | 判断依据 |
|---|---|---|
| 气压场、对流场和站点信息的联合表示 | [海气联合方案](multimodal.md) · [跨季海洋主干](../scripts/pooled_ocean.py) · [输入](../scripts/multimodal_fields.py) · [分支模型](../models/multimodal.py) | 同期、同一主干下比较完整模型与仅海洋适配。禁用、互换、共享分支，以及等权或错年对照解释差异 |
| 月均值之外的日风信息、上层盐度结构 | [物理假设与资料选择](physical-sources.md) | 同时接入逐日风和盐度后，比较去掉一支、保留月均、打乱日序和仅保留近表层的结果 |
| 时效和目标季对海洋预报的影响 | [日历与基准](lead-season.md) · [训练](../scripts/train_grid.py) · [评分](../scripts/score_grid.py) · [季节分组](../scripts/season_bands.py) · [权重重放](../validation/replay_grid.py) | 用完整的 1–23 个月、12 个起始月矩阵与原作者 CNN 比较。首行双月目标分开报告 |

[完整复现顺序](multimodal-run.md) · [逐日风与盐度输入](../scripts/physical_fields.py) · [风盐分支](../models/physical.py) · [联合训练](../scripts/multimodal_train.py) · [配对评分](../scripts/multimodal_score.py) · [原始场复算](../validation/audit_source_fields.py) · [独立权重重放](../validation/replay_multimodal.py)

## 已归档的冬季对照

| 试验 | 实现与核验 | 结果 | 解释范围 |
|---|---|---|---|
| 三种空间编码器 × 两种时间模型 | [网络](../models/factorial.py) · [训练](../scripts/train_djf.py) · [评分](../scripts/score_djf.py) · [独立重放](../validation/replay_djf.py) | [六组冬季比较](../results/nino34/README.md) · [全部汇总](../results/nino34/winter/) | 34 个冬季。用于选择海洋主干，不能作为独立确认 |
| 早期跨架构集成的气象订正 | [提取与回归](../scripts/nino_auxiliary.py) · [来源核对](../scripts/check_nino_sources.py) | [16 项滚动比较](../results/nino34/atmosphere/) | 两种海洋基准，不等同于单独的 FNO + Transformer |
| 单架构的标量订正 | [回归方案](../scripts/fno_winter_aux.py) | [18 冬季结果](../results/nino34/fno_winter/README.md) | 用 3 个月气象区域均值修正一个输出值，不能据此筛除整幅气象场 |
| 单架构的逐月特征缩放 | [预设方案](feature-fusion.md) · [实现](../scripts/fno_feature_fusion.py) | [六种调制对照](../results/nino34/fno_fusion/README.md) | 每月只有一个缩放因子。与标量订正复用同样 18 年，不能视为第二批独立证据 |
| 跨时效的标量订正 | [滚动订正](../scripts/grid_aux.py) · [独立重算](../validation/replay_auxiliary.py) | [逐格与逐时效汇总](../results/nino34/grid_atmosphere/README.md) | 17 或 18 个有效年份，缺测按共同样本处理，和新联合模型的输入、训练折不同 |

## 中期复现和方法探索

| 内容 | 代码与原始记录 | 用途 |
|---|---|---|
| Ham 等公开的 CNN 预报 | [核对脚本](../validation/audit_ham.py) · [相关系数](../results/Ham_scores.json) | 原作者 40 成员，与本项目训练出的 CNN 分列 |
| 中期提前 7 个月的 CNN 集合 | [中期复现](../replication/) · [季节结果](../results/lead07_ensemble/summary.csv) | 每个目标季 12 成员。原始标签和网格代理分开 |
| 早期跨季共享 CNN、MLP、LSTM 与迁移实验 | [首轮协议](../PROTOCOL.md) · [训练](../models/train.py) · [评估](../scripts/evaluate.py) · [结果](../results/pilot/) · [研究记录](findings.md) | 保留训练方法、对照和既往区域分析。当前只研究 Niño3.4 |
| 其他原型和敏感性 | [局地注意力](../models/field_attention.md) · [SODA 对照](../results/control/) · [气候基准](../validation/独立复核.md) | 诊断性材料，未进入联合模型的主对比 |
| 早期训练轮数试验 | [2 轮](../results/lead7_season12_ep2/) · [5 轮](../results/lead7_season12_ep5/) | 留作开发记录，不能和正式训练预算混报 |

## 如何核对基准

1984–2017 年的海洋对照用 34 个目标首年。冬季 DJF 的六组筛查与全年平均分开。单独检验新增资料时，2000–2017 年仅有 18 个年度折。每年内相邻目标窗口共享月份，重采样的单位是年。以下两种历史口径都先平均集合预测，再计算指标。

| 提前 7 个月、12 季等权平均的历史基准 | r | RMSE（℃） |
|---|---:|---:|
| Ham 等公开预测 | 0.738 | 0.618 |
| 中期 CNN 集合，预训练 | 0.727 | 0.606 |
| 中期 CNN 集合，微调 | 0.731 | 0.624 |
| 共享 CNN + LSTM，预训练 | 0.664 | 0.660 |
| 共享 CNN + LSTM，微调 | 0.640 | 0.677 |
| 共享 CNN + MLP，微调 | 0.705 | 0.634 |

[中期结果](../results/lead07_ensemble/summary.csv) · [跨季试验表](../results/pilot/metrics.csv)。早期的[多区域敏感性图](../results/pilot/skill.png)采用 5° 网格代理及 1984–2016 年共同完整样本，单独归档。
