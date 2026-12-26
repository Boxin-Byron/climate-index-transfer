# Climate Index Transfer

[![Reproducibility](https://github.com/Boxin-Byron/climate-index-transfer/actions/workflows/check.yml/badge.svg)](https://github.com/Boxin-Byron/climate-index-transfer/actions/workflows/check.yml)

**迁移学习在全球气候指数预测中的应用** · Seasonal climate index prediction with transfer learning

## 主线　Niño3.4 预报的长期记忆与季节差异

目标是预报赤道中东太平洋未来一个季节的海表温度距平。项目先复核 [Ham 等（2019）](https://doi.org/10.1038/s41586-019-1559-7) 的 CNN，再使用 FNO 逐月提取海洋空间特征，由 Transformer 建模时间变化。研究重点是预报技巧如何随时效和季节变化，以及哪些物理信息能进一步改善预测。

[研究结论与证据](docs/long-lead-findings.md) · [研究设计](docs/long-lead-design.md) · [文献与机制解释](docs/interpretation.md) · [共享架构](models/README.md) · [实验复现](docs/long-lead-run.md) · [实验索引](docs/experiments.md)

**长时效误差可以在不更换网络的情况下明显降低。** 在 1984–2017 年的 132 个提前量和目标季组合上，将 CMIP5 预训练从 24 轮缩短到 8 轮，提前 13–23 个月的平均 RMSE 从 0.8781 降至 0.7999 ℃。128 格的误差下降。[两因素对照](results/nino34/duration/README.md)还给出了随机失活的增量和同时区间。

[原定 XRO 共享模型](results/nino34/horizon/README.md)完整微调后为 0.8794 ℃。[XRO 预训练后只用标签更新 50 步](results/nino34/matched_steps/README.md)的探索性方案为 0.7994 ℃，同期 Ham 存档 CNN 为 0.7958 ℃。后两项误差点估计接近，尚不足以证明等效。

| 问题 | 已完成的诊断 |
|---|---|
| 跨春是否是原模型独有的困难 | [同一时效与同一目标的对照](results/nino34/calendar/README.md)分别检查时间跨度与起报月份。提前 2–9 个月，原逐格 FNO 和存档 CNN 跨春的平均相关降幅分别为 0.139 和 0.133。 |
| 哪个训练阶段出现过拟合 | [CMIP5 内部留出检验](results/nino34/member_holdout/README.md)发现，原 FNO 从第 8 轮预训练到第 24 轮，提前 15 与 22 个月的平均误差在 18 段模拟的未见年份中全部升高。[微调阶段](results/nino34/transfer_curve/README.md)单独检验。 |
| CNN 是否在相同训练安排下仍有优势 | [五种架构对照](results/nino34/lead_controls/README.md)发现，同一训练程序下 C30H30 与原 FNO 的误差差值区间包含零。[集合规模检验](results/nino34/size_control/README.md)比较了 3 和 40 个成员。 |
| 长期预报是否还保留海洋热状态 | [冻结表征的线性探针](results/nino34/memory_probes/README.md)显示，2–6 个月与 19–23 个月模型的时间向量重建当期 T300 的相关分别为 0.778 与 0.482。 |
| 季节和跨海盆相互作用有何影响 | [原版 XRO 算子核对](results/nino34/xro/README.md) · [改变动力系数与起报初值](results/nino34/seasonal_dynamics/README.md)。同一算子中切断跨组耦合会损害短期技巧，并降低长期误差。 |

![不同提前量和目标季的技巧及物理约束的配对检验](results/nino34/matched_steps/figures/matched_transfer.png)

## 海气联合预测与原始时效比较

| 研究问题 | 对照设计 | 结果 |
|---|---|---|
| [气压、对流和站点信息](docs/multimodal.md) | 海洋特征查询各气象来源，禁用、互换或共享编码分支 | [联合试验与消融](results/nino34/multimodal/README.md) |
| [逐日风与盐度层结](docs/physical-sources.md) | 打乱月内日序、替换为月均风、移除垂向盐差 | [来源对比图](results/nino34/multimodal/source_effects.png) |
| [预报提前量与目标季](docs/lead-season.md) | 1–23 个月，12 个目标起始月，按相同窗口比较存档 CNN | [完整矩阵和分组区间](results/nino34/grid/README.md) |
| [海洋基准敏感性](docs/seasonal-residual.md) | 恢复分季海洋起点，重新拟合新增模块，核对共同的 208 个窗口 | [追加诊断](results/nino34/seasonal_residual/README.md) |

**[时效与季节](results/nino34/grid/README.md)**　在 1984–2017 年的 34 年回报中，FNO + Transformer 相对 Ham 原作者的 40 成员 CNN 在提前 2、3 个月时降低全年 RMSE 18.9%、14.1%。提前 7 个月预测冬季时低 19.1%，同一时效全年平均高 2.6%。12 季平均相关系数连续达到 0.5 的最远提前量分别为 11 个月和 17 个月。

![提前量对应的12季平均相关系数和均方根误差](results/nino34/figures/lead_skill.png)

**[多源联合试验](results/nino34/multimodal/README.md)**　提前 7 个月，按年滚动检验 2000–2017 年的 12 个目标季。仅海洋适配、加入气压与卫星、再加入逐日风和盐度的 RMSE 依次为 0.6411、0.6447、0.6541 ℃。两次增量的配对区间均跨零。冬季局部改善对海洋预报起点敏感。这些资料已用于模型开发，结果需要未见年代复核。

[研究计划](PLAN.md) · [模型结构与参数](models/README.md) · [联合试验复现](docs/multimodal-run.md) · [数据定义](docs/data.md) · [代码与结果索引](docs/experiments.md) · [执行记录](STATUS.md)

## 已完成的前期对照

[冬季六种架构比较](results/nino34/README.md)中，FNO + Transformer 微调后的 RMSE 为 0.5255 ℃，同期中期复现 CNN 为 0.6549 ℃。这里比较的是提前 7 个月、34 个冬季的回报。两者训练预算与集合规模不同。

[输出订正](results/nino34/fno_winter/README.md)和[特征缩放](results/nino34/fno_fusion/README.md)研究的都是已压缩的气象变量。它们是方法对照，不用于判断整幅场能否提供新信息。所有旧试验、适用范围与程序入口见[实验索引](docs/experiments.md)。

## 复核

从仓库根目录运行。第一条只用 Python 标准库，复核中期 144 份预测记录及可用的汇总表。后续命令需 NumPy 和 SciPy，均无需下载气候数据或加载模型权重。

```bash
python -m unittest discover -s tests -v
python -m pip install "numpy>=1.21.5,<2.3" "scipy>=1.7.3,<1.17"
python replication/check_defense_numbers.py
python indices/test_indices.py
```

完整实验需要服务器数据和 PyTorch。请先阅读[环境、检验和运行顺序](docs/running.md)。原始 NetCDF、模型权重和私人材料不随代码发布。

## 目录

| 路径 | 作用 |
|---|---|
| [replication](replication/) | 中期复算、Ham 预报复现和 DeepENSO 结构检查 |
| [indices](indices/) | 海区面积加权、成员边界、标签重建与核验 |
| [models](models/) | FNO、时间 Transformer、分源编码器及早期网络 |
| [scripts](scripts/) | 输入构造、训练、评分、绘图和发布检查 |
| [validation](validation/) | 日历、气象资料、权重重放和指标复核 |
| [results](results/) | 按实验保留的指标、配对差值与汇总图 |
| [tests](tests/) | 无原始数据依赖的回归测试 |
| [tools/presentation](tools/presentation/) | 可配置的中文报告、演示和问答模板 |

## 权利与引用

本仓库公开供查阅，原创成果保留权利，未授予额外复用许可。第三方代码和资料按各自条款使用。详见[权利与来源](NOTICE.md)、[引用信息](CITATION.cff)、[问题反馈](CONTRIBUTING.md)和[安全说明](SECURITY.md)。
