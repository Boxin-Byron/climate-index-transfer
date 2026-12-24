# Climate Index Transfer

[![Reproducibility](https://github.com/Boxin-Byron/climate-index-transfer/actions/workflows/check.yml/badge.svg)](https://github.com/Boxin-Byron/climate-index-transfer/actions/workflows/check.yml)

**迁移学习在全球气候指数预测中的应用** · Seasonal climate index prediction with transfer learning

**[当前研究计划 · Niño3.4](PLAN.md)**　逐月空间编码采用 CNN、U-Net 或 FNO，时间建模采用 LSTM 或 Transformer。先比较六种组合，再检验大气与卫星观测的增量贡献。输入长度作为补充对照。其他海盆的既有结果保留归档。

项目从 [Ham 等（2019）](https://doi.org/10.1038/s41586-019-1559-7) 的 CNN 复现出发，用连续三个月的海表温度距平和上层 300 米平均温度距平，预测七个月后的季节指数。

[研究结论](docs/findings.md) · [数据与时间窗](docs/data.md) · [实验协议](PROTOCOL.md) · [服务器复现](docs/running.md) · [进度与后续工作](STATUS.md)

## 主要发现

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
