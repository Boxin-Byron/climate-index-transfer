# Climate Index Transfer

[![Reproducibility](https://github.com/Boxin-Byron/climate-index-transfer/actions/workflows/check.yml/badge.svg)](https://github.com/Boxin-Byron/climate-index-transfer/actions/workflows/check.yml)

**Niño3.4 预测中的海洋热记忆与远距离联系**

当赤道太平洋表面已经出现相似的暖异常时，哪些海洋信号能帮助判断一年后异常仍将维持、还是已经转相？项目以同一批海表温度和上层 300 米平均温度距平研究这一问题。采用相同的起报时刻、目标季和训练预算，比较大尺度谱混合、随海况变化的海区交互和局地卷积，并以强残差 CNN 及原作者 CNN 存档为参照。

[正式计划与物理假设](PLAN.md) · [架构图](docs/ocean-architecture.svg) · [复现实验](ocean/README.md) · [实施进度](STATUS.md) · [早期研究归档](HISTORY.md) · [资料定义](docs/data.md)

## 第一阶段 · 逐格时空融合

局地海温差异与海盆热状态在空间池化前共同进入时间注意力。每个预报时效和目标季单独学习。完整非线性模型 U 和一阶响应对照 T 已在同一真实起报条件下通过技术核查。源筛查从冬季预报开始。当前没有跨年份的预报技巧结论。

[定稿与判断规则](ocean_fusion/PLAN.md) · [训练与复核](ocean_fusion/README.md) · [单格技术结果](results/ocean_fusion/README.md)

## 第一阶段第七轮

**海洋热状态如何调制空间再分布的预报贡献？** 对赤道蓄热、东西温度结构和当前海表状态保留量纲。将余场交给 A、B、C，比较缓慢背景处理与有条件的空间读出。用独立成员估计空间增量的可信度，核查强事件与总体校准是否一致。

[动机与先导](ocean_state/PROBE.md) · [源成员先导表](results/ocean_state/probe.csv) · [固定方案](ocean_state/PLAN.md) · [结构图](docs/state-architecture.svg) · [第七轮复现与核验](ocean_state/README.md)

## 第一阶段第六轮

**跨时期预报偏差来自哪些输入变化？** [冻结模型的五因素分解](results/ocean_shift/PILOT.md)将赤道均值、赤道内部形态、两侧带、其余海域与围绕平均图的年际分布分开。后两个 SODA 时期，提前 13 至 23 个月的预报暖移主要对应两侧带和赤道内部空间分布。赤道平均温度项抵消了部分暖移。

[新结构](docs/shift-architecture.svg)分别编码赤道整体热状态与空间差异。训练期用同一 CMIP5 成员中相隔多年的平均图之差扰动赤道区外的背景温度。三种架构分别做四组配对，另留三个完整成员检查泛化。

**第六轮未达标。** 在 1950–1972 年 SODA 开发资料上，联合约束使 A、B、C 提前 13–23 个月的 RMSE 分别下降 0.0341、0.0289、0.0299 ℃。主要收益来自平均暖偏差下降。三项校正区间均跨零，相关点估计均下降，2–12 个月和留出成员上误差增加。仍停留在第一阶段。

[主要结果](results/ocean_shift/README.md) · [同一网络的交互检验](results/ocean_shift/INTERACTIONS.md) · [删年核查](results/ocean_shift/figures/omissions.png) · [按季节和时效的误差图](results/ocean_shift/figures/seasons.png) · [诊断方法](ocean_shift/DIAGNOSIS.md) · [训练前方案](ocean_shift/PLAN.md) · [复现与独立核验](ocean_shift/README.md)

## 第一阶段第五轮

**八个海区能否分别读出足够多的海洋状态？** A、B、C 仍逐时效、目标季和初值分别训练。对照读出秩上限 2、4、8，在相同主任务中区分通道方向和海区平均造成的信息损失。另用冻结网络检查西太平洋区内的东西差异。研究只使用 CMIP5 和 SODA 开发资料。

[预先约定](ocean_rank/PLAN.md) · [读出结构图](docs/rank-architecture.svg) · [西区空间对比](ocean_rank/WEST.md) · [训练、重放与统计](ocean_rank/README.md)

**[第五轮开发结果](results/ocean_rank/README.md)未达到晋级要求。** 提前 13 至 23 个月的六项主要误差变化区间都含零。同一网络截去额外方向时，六组相关均降低，五组 RMSE 却略降。相对零距平，九种配置都降低了去均值后的误差方差，但偏差平方的增加抵消了这些收益。从 1930 至 1944 年到 1950 至 1972 年，实况均值只降低 0.012 ℃，冻结模型的预报均值反而升高 0.181 至 0.226 ℃。这一时期差异限于开发资料。

[主要比较](results/ocean_rank/figures/paired.png) · [输入月份](results/ocean_rank/figures/origin.png) · [海温响应分解](results/ocean_rank/figures/offsets.png) · [独立复核](results/ocean_rank/AUDIT.md)

## 第一阶段第四轮

第四轮采用[地理双支路网络](docs/geo-architecture.svg)，在 302 个地理块上保留末月状态与两次月差。A、B、C 均为按提前量和目标季独立的模型。内层按 2–6、7–12、13–23 个月三个时效段决定预训练与读出修正。外层锁定后核查两支路、固定和学习通道，以及可以由另一支解释的部分。[开发约定](ocean_geo/PLAN.md) · [实现与复现](ocean_geo/README.md)

**[第四轮开发结果](results/ocean_geo/README.md)未支持进入下一阶段。** 2–6 月，三个模型的两条支路都通过整支错移的多重比较核查。13–23 月没有一条支路显示稳定的误差收益。总体表现最好的 A 在 SODA 1950–1972 年的平均 r 为 0.4887，RMSE 为 0.6231 ℃，仍高于第三轮对应模型的 0.6055 ℃。18 项岭修正配对均出现拟合误差降低、内层验证误差升高，九个入选组合均未应用修正。未运行历史回报。

[分支与条件错移](results/ocean_geo/figures/branches.png) · [各时效与目标季](results/ocean_geo/figures/skill.png) · [逐格变化](results/ocean_geo/figures/gains.png) · [独立复核](results/ocean_geo/AUDIT.md)

## 第一阶段第三轮

[A、B、C 逐格独立训练](ocean_cell/PLAN.md)覆盖提前 2–23 个月和 12 个滚动目标季。每格从头学习完整模型，只输出该格的 Niño3.4。缩减单网容量，并用五成员集合的 SODA 验证误差统一选停点。[逐格预报结构图](docs/cell-architecture.svg) · [训练、独立复核及分批执行](ocean_cell/README.md)

**[第三轮开发核查](results/ocean_cell/README.md)已完成，历史回报暂停。** 在全部 1,584 个架构、预训练轮次、提前量和目标季的组合中，错移原场直通路径造成的预报变化都最大。固定预训练第 4 轮，C 微调 24 轮后短时效误差上升、长时效的误差点估计下降。[分支图](results/ocean_cell/audit_figures/paths.png) · [时效与误差分解](results/ocean_cell/audit_figures/stopping.png) · [下一版设计，未训练](ocean_cell/DESIGN.md)

## 第一阶段第二轮

**[第二轮结果](results/ocean_memory/)未达到晋级标准。** 开发期从第 144 步延长到第 240 步，D2 的单成员验证误差增幅较小，长时效的历史回报仍未改善。历史回报平均相关 0.5818、RMSE 0.6868 ℃。相对 Ham 仅 2–6 月五个时效同时改善，双优格为 93/264。B 的相关差集中在 7–9 月起报组。C 的半年温度变化相关较高，冷暖转换命中率却更低。保留全部不利结果，仍只做第一阶段。

[第二轮物理假设与验收](ocean_memory/PLAN.md) · [计算约定](ocean_memory/CONTRACT.md) · [模型结构图](docs/memory-architecture.svg) · [B、C 与 Ham 的误差和演变](results/ocean_memory/BASELINES.md) · [物理读取实验设计](ocean_routing/PLAN.md) · [E 系列结构图](docs/routing-architecture.svg) · [E 系列开发期结果](results/ocean_routing/)

**[40 成员补充核查](results/ocean_memory/MEMBERS.md)**　用同一批历史日期，C40 比 Ham 的全表平均 RMSE 低 4.28%（0.6652 对 0.6949 ℃）。在 22 个提前量和 12 个目标季分别平均时，误差都更小。全表相关为 0.6211 对 0.6100。两项差值的配对区间都跨零，同时改善的覆盖率仍未达标。该事后比较不替换正式候选。[时效和季节图](results/ocean_memory/member_figures/context.png) · [公开表验算](tests/test_memory_release.py)

## 第一阶段首轮结果

**未达到双对照晋级条件。** 在 1984–2017 年的历史回报中，开发期锁定的 B 模型平均相关为 0.6099，平均 RMSE 为 0.6730 ℃。与 Ham 原作者集合相比，误差低约 3.2%，相关几乎持平，仅 10/22 个时效、7/12 个目标季和 141/264 格同时改善。与本次同预算 Hu 风格残差 CNN 相比，分别为 22/22、12/12 和 236/264。仍停留在只用海洋温度的第一阶段。

**海表温度相近时，赤道上层海洋的热状态与后续温差有关。** 在提前 13–18 个月的配对中，高低蓄热组的初始海表平均只差 0.001 ℃，目标季实况相差 0.566 ℃，B 的预报相差 0.325 ℃。模型能反映方向，却低估了温差的幅度。

[完整结果与不确定性](results/ocean/) · [时效和季节](results/ocean/figures/skill.png) · [热记忆与扰动](results/ocean/figures/memory.png) · [冷暖初态的差异](results/ocean/state/) · [同权重过拟合诊断](results/ocean/learning_summary.csv) · [独立复核记录](results/ocean/metadata/audit.json)

## 研究设计

三个月双变量输入，直接预报提前 2–23 个月的三个月平均 Niño3.4。比较每一个时效、每一个目标季，特别关注 13–23 个月。用区域温度扰动、控制当前海温后的上层热状态关联和跨年替换检查预报信号。所有有关物理作用的解释限于模型敏感性和历史回报。

| 路径 | 内容 |
|---|---|
| [ocean/](ocean/) | 第一阶段全新实现，训练、检验与独立审计分开 |
| [results/ocean/](results/ocean/) | 第一阶段脱敏汇总和研究图 |
| [HISTORY.md](HISTORY.md) | 上一轮各模块、数据边界、统计结果与局限 |
| [docs/experiments.md](docs/experiments.md) | 原路径下的历史实验复现索引 |

早期的多源网络和 XRO 研究已封存。GODAS 1984–2017 是已经研究过的历史回报区间。新模型用 SODA 开发时段选择，目标首年 2018 起继续保留。完整原始资料、逐年预测与权重不随仓库发布。

## 权利与引用

本仓库公开供查阅，原创成果保留权利，未授予额外复用许可。第三方代码和资料按各自条款使用。详见[权利与来源](NOTICE.md)、[引用信息](CITATION.cff)、[问题反馈](CONTRIBUTING.md)和[安全说明](SECURITY.md)。
