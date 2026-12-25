# Climate Index Transfer

[![Reproducibility](https://github.com/Boxin-Byron/climate-index-transfer/actions/workflows/check.yml/badge.svg)](https://github.com/Boxin-Byron/climate-index-transfer/actions/workflows/check.yml)

**迁移学习在全球气候指数预测中的应用** · Seasonal climate index prediction with transfer learning

**[最新结果 · 冬季 Niño3.4](results/nino34/README.md)**　六种时空组合和大气、卫星资料增量试验已完成。输入长度作为补充对照。其他海盆的既有结果保留归档。

项目从 [Ham 等（2019）](https://doi.org/10.1038/s41586-019-1559-7) 的 CNN 复现出发，用连续三个月的海表温度距平和上层 300 米平均温度距平，预测七个月后的季节指数。

[研究计划](PLAN.md) · [数据与时间窗](docs/data.md) · [服务器复现](docs/running.md) · [研发分工](docs/antigravity-brief.md) · [研究进度](STATUS.md)

## 冬季主试验

用 4–6 月的海温场预测 12 月至次年 2 月。在 1984–2017 年的 34 个冬季，**FNO + Transformer** 微调后的 RMSE 为 **0.5255 ℃**，中期复现 CNN 为 **0.6549 ℃**，相对降低 **19.8%**。去掉 1997/98 和 2015/16 两次强事件，误差仍降低。六组采用相同训练预算，中期 CNN 使用不同的训练轮数和集合规模。以上是历史回报，尚需独立年代复核。

| 逐月空间编码 | LSTM 微调 RMSE（℃） | Transformer 微调 RMSE（℃） |
|---|---:|---:|
| CNN | 0.689 | 0.726 |
| U-Net | 0.720 | 0.748 |
| FNO | 0.594 | **0.525** |

在[仅使用 FNO + Transformer 的 18 冬季滚动检验](results/nino34/fno_winter/README.md)中，SOI 和海平面气压差合用使 RMSE 从原始海洋的 0.584 降到 0.545 ℃，但配对区间跨零。卫星 OLR 三分区未进一步降低误差。下图为此前的跨架构试验，两个海洋输入与本轮不同。

![冬季时空组合及不同信息源的配对误差区间](results/nino34/comparison.png)

## 第一轮归档 · 跨季共享模型

[第一轮研究记录](docs/findings.md) · [第一轮实验协议](PROTOCOL.md)

在原始 Niño3.4 标签上，**CNN–LSTM 没有超过中期 CNN 集合**。两者训练预算和集合规模不同。更接近的对照是保持参数量与数据不变，只替换时间模块。三个月输入下，MLP 的微调后 RMSE 比 LSTM 低 0.043 ℃。尚不能据此判断更长序列的表现。

| 1984–2017 年回报，12 季等权平均 | Pearson r ↑ | RMSE（℃）↓ |
|---|---:|---:|
| Ham 等公开预测 | 0.738 | 0.618 |
| 中期 CNN 集合，预训练 | 0.727 | 0.606 |
| 中期 CNN 集合，微调 | 0.731 | 0.624 |
| 共享 CNN–LSTM，预训练 | 0.664 | 0.660 |
| 共享 CNN–LSTM，微调 | 0.640 | 0.677 |
| 共享 CNN–MLP，微调 | 0.705 | 0.634 |

[中期结果](results/lead07_ensemble/summary.csv)与[本轮结果](results/pilot/metrics.csv)均先平均预测再评分。下图采用独立构造的 5° 海温代理和共同完整年份 1984–2016，口径与上表不同。

![四个海温指数相对零距平的误差及微调前后的配对区间](results/pilot/skill.png)

## 复核

从仓库根目录运行。第一条只用 Python 标准库，复核中期 144 份预测记录与本轮表格。后续命令需 NumPy 和 SciPy，均无需下载气候数据或加载模型权重。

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
| [models](models/) | 共享空间编码器、LSTM 和等参数量 MLP |
| [scripts](scripts/) | 资料准备、Slurm 作业、对照、评分、绘图及发布检查 |
| [validation](validation/) | 独立时效复核和气候基准敏感性实验 |
| [results](results/) | 中期小型结果、本轮评估和补充对照 |
| [tests](tests/) | 无原始数据依赖的回归测试 |
| [tools/presentation](tools/presentation/) | 可配置的中文报告、演示和问答模板 |

## 权利与引用

本仓库公开供查阅，原创成果保留权利，未授予额外复用许可。第三方代码和资料按各自条款使用。详见[权利与来源](NOTICE.md)、[引用信息](CITATION.cff)、[问题反馈](CONTRIBUTING.md)和[安全说明](SECURITY.md)。
