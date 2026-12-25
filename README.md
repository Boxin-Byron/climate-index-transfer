# Climate Index Transfer

[![Reproducibility](https://github.com/Boxin-Byron/climate-index-transfer/actions/workflows/check.yml/badge.svg)](https://github.com/Boxin-Byron/climate-index-transfer/actions/workflows/check.yml)

**迁移学习在全球气候指数预测中的应用** · Seasonal climate index prediction with transfer learning

## 主线　海气联合预测 Niño3.4

目标是预报赤道中东太平洋未来一个季节的海表温度距平。项目先复核 [Ham 等（2019）](https://doi.org/10.1038/s41586-019-1559-7) 的 CNN，再使用 FNO 逐月提取海洋空间特征，由 Transformer 建模时间变化。当前检验哪些物理信息能够进一步提高预报精度，以及它们应如何接入网络。

| 研究问题 | 对照设计 |
|---|---|
| [气压、对流和站点信息](docs/multimodal.md) | 海洋特征查询各气象来源，比较独立编码、共享权重、交换分支、禁用单一来源与训练期错年 |
| [逐日风与盐度层结](docs/physical-sources.md) | 比较日序与月均值，打乱月内日序。比较近表层盐度与额外的垂向盐差 |
| [预报提前量与目标季](docs/lead-season.md) | 1–23 个月及 12 个起始月，按同一目标和年份对照原作者公开预报。双月目标单独报告 |

**[多源联合试验结果](results/nino34/multimodal/README.md)**　固定提前 7 个月，按年滚动检验 2000–2017 年的 12 个目标季。仅海洋适配、加入气压与卫星、再加入逐日风和盐度的 RMSE 依次为 0.6411、0.6447、0.6541 ℃。两次增量的配对区间均跨零。海洋全矩阵使用 1984–2017 年，须按相同年份和基准比较。当前历史资料已用于模型开发，结果需要未见年代复核。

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
