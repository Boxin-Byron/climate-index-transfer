# Climate Index Transfer

[![Reproducibility](https://github.com/Boxin-Byron/climate-index-transfer/actions/workflows/check.yml/badge.svg)](https://github.com/Boxin-Byron/climate-index-transfer/actions/workflows/check.yml)

**Niño3.4 预测中的海洋热记忆与远距离联系**

当赤道太平洋表面已经出现相似的暖异常时，哪些海洋信号能帮助判断一年后异常仍将维持、还是已经转相？项目以同一批海表温度和上层 300 米平均温度距平研究这一问题。采用相同的起报时刻、目标季和训练预算，比较大尺度谱混合、随海况变化的海区交互和局地卷积，并以强残差 CNN 及原作者 CNN 存档为参照。

[正式计划与物理假设](PLAN.md) · [架构图](docs/ocean-architecture.svg) · [复现实验](ocean/README.md) · [实施进度](STATUS.md) · [早期研究归档](HISTORY.md) · [资料定义](docs/data.md)

## 研究设计

三个月双变量输入，直接预报提前 2–23 个月的三个月平均 Niño3.4。比较每一个时效、每一个目标季，特别关注 13–23 个月。用区域温度扰动、控制当前海温后的上层热状态关联和跨年替换检查预报信号。所有有关物理作用的解释限于模型敏感性和历史回报。

| 路径 | 内容 |
|---|---|
| `ocean/` | 第一阶段全新实现，训练、检验与独立审计分开 |
| `results/ocean/` | 第一阶段脱敏汇总和研究图 |
| [HISTORY.md](HISTORY.md) | 上一轮各模块、数据边界、统计结果与局限 |
| [docs/experiments.md](docs/experiments.md) | 原路径下的历史实验复现索引 |

早期的多源网络和 XRO 研究已封存。GODAS 1984–2017 是已经研究过的历史回报区间。新模型用 SODA 开发时段选择，目标首年 2018 起继续保留。完整原始资料、逐年预测与权重不随仓库发布。

## 权利与引用

本仓库公开供查阅，原创成果保留权利，未授予额外复用许可。第三方代码和资料按各自条款使用。详见[权利与来源](NOTICE.md)、[引用信息](CITATION.cff)、[问题反馈](CONTRIBUTING.md)和[安全说明](SECURITY.md)。
