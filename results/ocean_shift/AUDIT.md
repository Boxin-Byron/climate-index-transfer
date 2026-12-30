# 第六轮核验记录与表格索引

[研究结果](README.md) · [先导诊断](PILOT.md) · [正式比较](../../ocean_shift/PLAN.md) · [补充诊断](../../ocean_shift/SENSITIVITY.md) · [复现命令](../../ocean_shift/README.md)

## 范围和证据

1. 训练前在[主试验提交](https://github.com/Boxin-Byron/climate-index-transfer/commit/943e78a601bea7fe005bedf5af037f7f28920368)固定结构、配对优化、指标、重抽样和独立复核程序。[补充检查](https://github.com/Boxin-Byron/climate-index-transfer/commit/abfbfa85aa91cff2f6ccfe2377387597556a2f98)在本轮训练完成、查阅评分前另行登记，不改变主判定。
2. 用同一组初值，分别在两个队列复现上轮 R4 的 A、B、C，固定提前 13 个月、DJF、初值 42，第 1、4 轮共 12 份控制全部一致。主试验新增 11,880 个网络，跨成员折新增 4,320 个。四个打包训练作业分属不同物理节点和两个分区，另把短任务分散到可用分区。没有逐模型提交作业。
3. [训练复核](../../validation/check_shift_fit.py)检查全部 5,040 组输入、成员、初值、增强和 32,400 份新状态，最大数值差 5.94 × 10⁻¹⁵。利用同一训练实现对预定的 21 个网络从头重跑，四轮损失和 42 份状态逐项相同。重跑检查执行可重复性，不代表独立重写或重复优化全部网络。
4. [独立重放](../../validation/replay_shift_forecasts.py)从原始档案重建月份、湿格和变换，用另一条前向计算路径逐一核对 40,320 份状态的预报。该数包含上轮 R4 的 7,920 份状态。3,960 组主试验和 1,080 组留出成员试验共四个分片，最大绝对差 3.58 × 10⁻⁷ ℃，预定容差 10⁻⁵ ℃。
5. [独立评分](../../validation/check_shift_scores.py)及[机制检查](../../validation/check_shift_mechanism.py)从同批预报和原始标签复算全部 13 张表，共 8,959 行。重抽样的两种实现分别使用年份计数权重和显式年序列。只有复核通过的汇总表可以发布。[公开表格交叉检查](../../tests/test_shift_release.py)不需要原始数据，不能替代服务器上的独立重放。

## 表格口径

- [支持范围](support.csv)、[区域量](fields.csv)与[月份对齐](alignment.csv)均基于已使用的海洋档案。[五因素分解](drift.csv)按格替换四类平均图和年际分布。[加扰强度](exposure.csv)在三种架构之间去重，包含未加扰样本。
- [逐格](scores/cells.csv)、[逐时效与逐季](scores/axes.csv)、[时效段](scores/bands.csv)、[两两比较](scores/comparisons.csv)都用 1950–1972 年。season 是目标季首月，lead 是最后输入月到目标季中心月的距离。rmse 是格内开方后再平均，不能用平均 MSE 的平方根替代。bias2 是逐格偏差的平方再平均。全零预报相关无定义，不记作零。
- [跨块长变化](scores/robustness.csv)的 gap_ms 对每格的两个时期偏差相减后平方，再跨格平均。三项预定 SP 减 R 对比使用 family_lo 和 family_hi。其余区间只适用于单项。[二因素主效应与交互](scores/factorial.csv)基于逐格评分的线性对比。
- [跨期迁移](scores/transfer.csv)、[早期学习曲线](scores/learning.csv)、[训练与留出成员](scores/members.csv)要分别阅读。成员表的 lead=0 表示六个探针时效的平均。先对每个成员单独计算每格跨年的分数，再等权平均。
- [时期转换](scores/transition.csv)的 month=0 表示全部末输入月份。level 与 rest 将交互平分，外区、侧带的静态交换只对后两个时期定义。[年份错移](scores/reliance.csv)采用 ±5、±11 年四种位移分别评分再平均，不拟合任何订正。
- [热扰动](scores/thermal.csv)在实况输入上成对改变 T300a。gain 是有符号平均，mean_abs_gain 是对初值先平均再取绝对值。强冷暖的[事件振幅](scores/extremes.csv)使用早期同季均值作基线，先在各季内平均，再对有事件的季节等权。
- [有符号变化区间](uncertainty.csv)共 225 行。前期和后期内部独立取块，各组、格子、标签和预报同步。R 的五个反事实贡献仅在原时期均值图固定时成立。重抽改变年际样本，不能估计均值图本身的全部不确定性。

## 服务器留档的摘要

摘要绑定验收时的 JSON 记录及其所引用的文件。原始温度场、模型权重、单年预报、重抽索引和收据保留在计算环境中。公开表可按仓库版本定位。以下校验值本身不能还原或独立复现私有运行。

| 记录 | SHA-256 |
|---|---|
| `profile_review` | `d21e3c6e6da56aed47ded0302d4c21b1e2b2f8f2a4cef2f444b33e39fd7eefb6` |
| `drift_review` | `353756ae45c5b2e124162b33fe7cf710f269239e6b9dd9d14bb841a95194d4ce` |
| `design` | `6a56d7b69c2e6876349f54718e882d43c215c7a057293dc7c5616e7a6837d6fd` |
| `selection` | `c73641b9f069306a95fb20586033719b4ea396dafe08c2e52845a0b5722b621a` |
| `fit_review` | `2e4c9f5e637d1ff2e83ce4ecbb247f674023466905ac77f945fd8e0d2e203cb0` |
| `repeat_review` | `3945bb6201e85353b74842f447802b5cad23995efe550ba4baf5e9cfff3c979c` |
| `forecasts` | `0c58f03ade98e957c3699f9447a6d9a081b01098ffef9b86421b1dae0c892d98` |
| `forecast_review` | `8ca14d4c3e821eaf825c532f7e4f419222ec5fb600cf228f8f3495eb319bcd1b` |
| `report` | `4389b7ecc7ea14e26637f11cc3c5de13ee663cf572df339be2b6d0cc8c35719d` |
| `score_review` | `a5e5e0cf39a1152b4aa7d09706b314b400672cd750b40c397c6940ae118eb0e0` |
| `exposure` | `ec4f5bc5b9869a71ecedc68715f9b686992578a825ff97c040d06f2c15d9a96a` |
| `uncertainty_review` | `d3dd9a4949ffe0163de85dc987ca035809fcd3b51d1b188efa7feefd676c621c` |

同权重比较的验收摘要为 `fcac27455a1a74c1df8c7bf55445ff9e79826e2ecd2cb68db89b9a7bbdc0b6bc`。

[同权重留出成员检查](analogs.csv)额外重放跨成员折第 1 轮冻结权重 2,160 份，最大预报差 2.38 × 10⁻⁷ ℃。每个成员单列，独立复算 144 行。详见[补充方案](../../ocean_shift/SENSITIVITY.md)。

### 查看主结果后的交互核查

[同权重推理方案](../../ocean_shift/COUPLING.md)登记在 [165e4bf](https://github.com/Boxin-Byron/climate-index-transfer/commit/165e4bf3c3a691ae0492f6b184222ccae362cdc9)。[独立重放](../../validation/replay_shift_coupling.py)覆盖 15,840 份主试验权重及 4,320 份跨成员折权重。每个权重都与正式预报使用的文件和张量摘要对应。重算温度场拆分、K 预报、背景交换、热扰动和跨成员预报，最大绝对差 7.15 × 10⁻⁷ ℃。S、SP 两组逐年核对切换前后的静态外区差值，符合预设恒等式。[独立统计](../../validation/check_shift_coupling.py)复算 324 行。

[诊断结果](INTERACTIONS.md)区分原权重改变与同权重交互切换。四张表的 old 均指该行权重正常使用的 J 或加性预报，k 表示同权重下的部分交互预报。mixed 和 abs 分别表示混合响应的有符号和绝对值平均。delta 均为后者 K 减相应 old。成员表的 lead=0 为 6 个固定时效等权平均，按时效与架构锁定与主试验相同的轮次。

验收摘要为 `263ad026634fbde153d46348c895d3d10e9332a45a1e545433c524121720bcdd`。

### 重新计算删除年份后的背景场

[连续三年删除](omissions.csv)包括完整对照、34 个单删和各时期移除一个最大实况平方平均区间。复用原 R4 的 1,980 份长时效权重，每次删除都重新生成四类平均图及年际残差。独立计算原端点和 32 种组合，最大预报或组合均值差为 3.58 × 10⁻⁷ ℃。1,980 份权重全部核验，108 行分解通过复算。分量顺序为赤道均温、赤道内部形态、南北两侧带、其余海域、年际分布。每种情形先在格内对年份取平均，端点按容差核对后用原签收值。

验收摘要为 `0cc5f03aed1c4f651fd0d4f3098e1eefb56bf9c9ff074ee5089a067b0ab1e4b5`。详见[生产代码](../../ocean_shift/omissions.py)及[独立重放](../../validation/replay_shift_omissions.py)。

[附加表格检查](../../tests/test_shift_physics_release.py)可在没有模型和温度场的条件下核对公开表的对应关系。完整记录、热扰动曲线和删除范围都从相同汇总表作图。本轮共 35 个集群作业，跨三个分区的五个物理节点，逐条核对退出码均为零。同一节点上没有两份本轮作业时间重叠。
