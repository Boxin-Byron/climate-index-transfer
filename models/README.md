# Niño3.4 时空模型

## 多时效共享的海洋网络

[HorizonNet](horizon.py)把同一次起报的 22 个时效放到同一个模型中。输入为连续三个自然月的 SST 和 T300 距平。输出为未来 22 个重叠三月窗口的 Niño3.4，首个窗口从起报后第一个月开始。各时效都直接使用起报信息，预测过程中不需要把上个时效的输出再送回网络。

```mermaid
flowchart LR
    A["3 monthly SST and T300 fields"] --> B["Full input grid FNO"]
    A --> C["Pacific crop and monthly changes"]
    C --> D["Local CNN"]
    A --> E["10 regional states and changes"]
    E --> F["State encoder"]
    B --> G["32 channels per month"]
    D --> G
    F --> G
    H["Input calendar phase"] --> G
    G --> I["3-token Transformer"]
    I --> J["Shared lead decoder"]
    E -->|"Last state and change"| J
    K["Lead and target month"] --> J
    J --> L["22 seasonal forecasts"]
    E -->|"Initialization"| M["XRO trajectory"]
    M -.-> N["Training loss"]
    L --> N
    O["Observed seasonal label"] --> N
```

**空间与变化。** FNO 处理整个输入场（55°S–60°N，覆盖所有经度），复用两层频谱卷积和逐点旁路，每个输入月压成 32 维。局地分支截取 10°S–10°N、120°E–80°W 的 5 × 33 个格点，在原分辨率上做两次 3 × 3 卷积。海区通道读取[十个起报状态](../scripts/horizon_data.py)。这两条附加路径都在逐月距平旁拼接相邻月差，第一帧变化量置零。

**时间与时效。** 各分支投影到 32 维后相加，并加入当前历月的年周期和半年周期正余弦。三帧通过同一层四头 Transformer。在每个时效，解码器接收末帧隐藏状态、16 维可学习时效嵌入、归一化时效、目标中心月的谐波相位，以及绕过全场压缩的末月十态和相邻月差。共享隐藏层有 64 个单元。训练在时间模块的输入和输出各使用 25% 随机失活。

| 配置 | 可训练实数标量 | 变化 |
|---|---:|---|
| 旧逐格 FNO + Transformer | 75,155 / 格 | 每个时效和目标季独立一套 |
| `blind` | 78,739 | 跨时效与季节共享，不输入历月 |
| `shared` | 79,123 | 加入月相 |
| `local` | 95,510 | 月相和赤道太平洋局地路径 |
| `state` | 82,131 | 月相和十态路径 |
| `both`、`ro`、`linear`、`xro`、`shrink` | 98,518 | 两条路径都启用，训练目标不同 |

复数参数按两个实数计。最后五种配置的神经网络相同，初值按种子对齐。[物理算子](recharge.py)按训练段独立估计，参数不进入神经网络的梯度更新。在主试验中，物理轨迹只在优化目标里使用。其增量需要和相同架构、相同权重的零目标约束一起判断。

[训练程序](../scripts/train_horizon.py) · [时间切分与主对比](../docs/long-lead-design.md) · [评分程序](../scripts/score_horizon.py) · [重放](../validation/replay_horizon.py) · [独立统计](../validation/audit_horizon_stats.py)

### 补充试验　预报时按提前量混合

针对[切断连接的效果随时效变号](../results/nino34/seasonal_dynamics/README.md)这一现象，另建[四路门控模型](routed_forecast.py)。同一预训练权重可给出神经预报。完整的十态振子和切断部分连接的十态振子提供两条物理轨迹。第四路为零距平，允许随时效减小预报振幅。

门控网络接收 13 个输入，包括时效、起报和目标中心月各自的年与半年正余弦相位，以及 T、H、ΔT、ΔH。两层全连接网络有 12 个隐藏单元，经过 SiLU 和 softmax 后，为每个起报和时效生成四个非负系数，系数之和为 1。它额外使用 220 个参数。各路共享起报信息，系数大小无法识别各路的独立贡献。

[微调](../scripts/train_routed.py)时，按连续起报月分十块交叉拟合两条物理轨迹，避免在物理方程估计时使用该块的初值和预测期。检验时，物理轨迹由对应的 SODA 训练段估计的算子产生。这里的物理预报是混合输入，主试验中的物理预报仅是训练期软目标。

[门控汇总与配对比较](../results/nino34/routed/README.md)

### 补充试验　限制迁移期间能改变的特征

[受限微调](anchored.py)从同一个 XRO 约束的 CMIP5 预训练模型出发。`readout` 只开放共享解码器的末层，保留了 65 个可训练标量。`adapter` 固定原解码器的预报，在其输出上加一个残差。该分支读取同一个 64 维隐藏向量，经 8 维线性层、GELU 和 1 维输出层得到残差。22 个时效共用这一分支。输出层的权重和偏置初始化为零，总计训练 529 个参数。

[运行脚本](../scripts/train_anchored.py)同时提供全参数微调及去掉微调期物理损失的两个对照。每个分支保留早期与末步快照。`full` 还保存用预训练和末步权重的中点进行推理的预报。设计动机与适用范围见[迁移诊断](../docs/transfer-drift.md)。

## 早期跨季迁移与多源融合

[跨季主干](../scripts/pooled_ocean.py)给每个月的 FNO 编码加入目标季的日历信息。每个随机种子训练一套跨季共享的模型，避免直接合并不同目标季独立训练的隐藏通道。冻结主干后，[海气联合模块](multimodal.py)用海洋向量查询气压场、卫星辐射场和站点 SOI 的特征，更新三个月各自的 32 维向量，再送入时间 Transformer。

在完整扩展中，[逐日风和暖池盐度](../docs/physical-sources.md)各有一个[专用编码分支](physical.py)，分别表示日尺度演变和垂向盐差的空间分布。下图展示完整模型每个时间步的数据流。三个时间步复用同一组参数，再通过时间自注意力交互。检验方法见[联合试验方案](../docs/multimodal.md)。

```mermaid
flowchart TB
    O["SST and T300 anomalies"] --> F["Frozen FNO + seasonal phase"]
    F --> Z["Ocean state z · 32"]
    Z --> Q["Ocean query q · 4"]
    P["Sea-level pressure"] --> D["Low-frequency DCT + projection"]
    R["Satellite OLR"] --> C["Spatial CNN"]
    I["Station SOI"] --> L["Linear projection"]
    W["Daily zonal wind"] --> T["Three-day CNN + masked pooling"]
    S["Salinity and vertical difference"] --> V["Two-channel spatial CNN"]
    D --> A["Source attention + null option"]
    C --> A
    L --> A
    T --> A
    V --> A
    Q --> A
    Q --> U["Bounded update · 32"]
    A --> U
    U --> B["Add to the ocean state"]
    Z --> B
    B --> H["Three monthly states"]
    H --> M["Frozen temporal Transformer"]
    M --> Y["Frozen linear head · seasonal Niño3.4"]
    classDef frozen fill:#e3effd,stroke:#376798,color:#163758
    classDef trained fill:#e2f5e9,stroke:#29785a,color:#133e31
    class F,M,Y frozen
    class Q,D,C,L,T,V,U trained
```

### 每个分支能学习什么

令 m 为某个海洋输入月，z 为该月海洋表示。气压、卫星、站点和风场读取 m−1 月，盐度读取 m−2 月。各分支产生 4 维向量 hᵢ，使用独立的来源标记。空候选的向量为零。海洋查询决定各来源在本时间步的相对权重。

$$
q = \tanh(W_q\,\mathrm{LayerNorm}(z)+b_q),\qquad
\alpha_i = \mathrm{softmax}_i\left(q^\mathsf{T}h_i/2\right).
$$

$$
\tilde z = z + 0.25\,s\odot\tanh\left[W_o\left(q+\sum_i\alpha_i h_i\right)+b_o\right].
$$

s 是该折训练样本内各海洋通道的均方根，下限为 0.001。输出层的权重和偏置从零开始，初始表示须与原始海洋表示逐位相同。该模块能分别改变 32 个通道，也允许通过空候选降低气象输入的影响。注意力分配只用于描述网络计算。

| 模块 | 可训练实参数 | 用途 |
|---|---:|---|
| 海洋查询和增量投影 | 292 | 所有适配模型共有，单独对应 `ocean` |
| 低频气压编码 | 100 | 3 × 8 个带符号模态的投影 |
| 卫星 OLR 编码 | 120 | 局地卷积和分区特征投影 |
| SOI 投影 | 8 | 单一站点指数的逐月表示 |
| 逐日风编码 | 136 | 有效三日卷积响应的平均值与极大值 |
| 盐度编码 | 90 | 表层盐度与垂向盐差的局地组织 |

冻结的跨季主干含 75,219 个实参数。每个训练折的 `joint` 学习 520 个参数，`both` 学习 746 个参数。主比较同时改变输入和可训练容量。相同结构下的日序、遮蔽盐差、移位、均匀权重等对照可以进一步区分变化来源。

## 历史对照　逐月空间编码与时间建模

[逐格 FNO 的逐层结构图](../docs/figures/fno_baseline.png) · [空间压缩位置、候选设计及历史逐格核算](../results/nino34/historical_coverage/README.md)

[研究计划](../PLAN.md)中的六种组合共享 [SeasonalForecaster](factorial.py) 接口。输入为按时间升序的 `[批次, 月份, 2, 24, 72]` 海温场。每个月使用同一空间网络，压缩后的 6 × 18 个空间位置按固定顺序进入投影层。每月产生 32 维向量，时间模块读取最后一个时刻的状态，再经线性回归头输出一个冬季指数值。架构针对这套网格和小样本任务做了简化。

| 逐月编码 | 空间路径 | + LSTM | + Transformer |
|---|---|---:|---:|
| CNN | 经度环绕卷积，纬度填零，两步降采样 | 42,909 | 43,165 |
| [U-Net](https://arxiv.org/abs/1505.04597) | 两次下采样、转置卷积上采样与跳接，融合不同尺度 | 59,113 | 59,369 |
| [FNO](https://arxiv.org/abs/2010.08895) | 两层频谱卷积，正负纬向频带分别学习复权重，与局部 1 × 1 分支相加 | 74,899 | 75,155 |

数字为三个月输入时按实数计的存储参数量，每个复数权重计两个实数。实数场傅里叶变换的零经向频带存在共轭冗余，存储量不能等同于独立自由度。LSTM 为 32 维单层递归网络。[Transformer](https://arxiv.org/abs/1706.03762) 采用单层四头自注意力，位置编码由正弦函数初始化后可训练。各模型参数量和计算量均应单列，不能把差异完全归因于某个算子。

从仓库根目录执行 `python -B -m unittest discover -s models -p test_factorial.py -v` 运行合成测试。检查包括时间顺序、空间位置、跳接、频谱分支和反向传播。测试通过只表示实现符合设计。

## 既有跨季共享模型实验

本轮检验三个问题。第一，加入 SODA 是否改善预训练模型的相关系数和幅度误差。第二，同样使用 5 轮 SODA 时，CMIP5 预训练能否改善结果。第三，在相同输入和参数量下，LSTM 的时间递推能否超过直接拼接三个月的特征。

## 数据与时间对应

使用中期复现实验归档的 CMIP5、SODA、GODAS 海温距平和上层 300 米温度距平，沿用原文件的数值与海陆零值编码。每一行从目标起始年前两年的 1 月开始。网格为 24 纬度 × 72 经度。每季输入三个完整月，每月有 SST 和 T300 两个通道。

目标季首月的零基序号为 `k=0…11`。输入切片为 `[16+k:19+k]`，最后一个输入月到目标季中间月相隔 7 个月，距目标季首月 6 个月。JFM 对应上一年 5–7 月，DJF 对应当年 4–6 月。DJF 1997 代表 1997 年 12 月至 1998 年 2 月。

| 数据 | 行数 | 使用方式 | 标签文件 |
|---|---:|---|---|
| CMIP5 | 2,961 | 全部行预训练 | `CMIP5.label.12mon.1863_2003.nc` |
| SODA | 100 | 全部行微调或单独训练 | `SODA.label.12mon.1873_1972.nc` |
| GODAS | 36 | 跳过前两行，检验 1984—2017 年 | `GODAS.label.12mn_3mv.1982_2017.nc` |

归档 GODAS 的 `12mon` 和 `12mn_3mv` 共 432 个标签逐元一致，`12mn_2mv` 与两者均不同。用 5°S–5°N、170°W–120°W 内 SST 的简单格点均值复核前八个目标季，整体偏移 −2 到 +2 个月时，三套资料与原始标签的最高相关均出现在 0 偏移。CMIP5、SODA、GODAS 的零偏移相关分别为 0.99295、0.98967、0.99264。此检查仅核对月份，格点平均不能代替原始标签。

## 预先固定的对照

每个种子、每个目标指数独立训练一个跨 12 季共享的网络。经度周期填充，纬度零填充。逐月使用两层步长为 2 的卷积获得 32 维表征，附加目标月份的正余弦编码。LSTM 隐藏维度为 32。并行对照 MLP 将三帧表征拼接后输入宽度为 84 的隐藏层。两者各有 51,941 个可训练参数。

| 输出列 | 训练方式 | 解释 |
|---|---|---|
| `CMIP5` | AdamW，学习率 0.002，8 轮 | 预训练结束时的独立权重副本 |
| `SODA` | 从 CMIP5 权重开始，全网微调 5 轮，学习率 0.0005 | 与 CMIP5 比较微调效应 |
| `SODA_only` | 从原随机初值开始，同一 SODA 批次次序、步数和学习率 | 与 SODA 比较固定微调预算下的初始化效应 |

各阶段重置优化器，批量上限 128，不丢弃尾批，权重衰减 0.0001，梯度范数裁剪为 1。损失为均方误差。SODA_only 没有得到额外训练预算或独立选参，不代表其可达到的最优表现。所有模型都在读取本次 GODAS 检验资料前冻结、落盘。中期已经查看过该段历史，因此这仍是回报检验，不能视为从未见过的独立外检。不得据此选择表现最好的种子、月份或模型再宣称样本外优势。

## 在计算节点运行

依赖 Python 3.9 及以上、NumPy、SciPy、PyTorch 2.x CPU 版。以下示例从含 `models/`、`data/` 的服务器项目目录运行，事先通过 Slurm 申请计算资源。训练脚本无联网、下载或软件安装逻辑。

```bash
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python -u models/train.py --data data --out runs/check --threads 1 --smoke
python -u models/train.py --data data --out runs/lstm-s42 --threads 4 --seed 42
python -u models/train.py --data data --out runs/mlp-s42 --threads 4 --seed 42 --temporal mlp
ENSO_DATA="$PWD/data" python -B -m unittest discover -s models -p test_train.py -v
```

输出目录须为空。快检只用 CMIP5 与 SODA 各 8 行训练 1 轮，并跳过 GODAS。测试套件使用合成输入校验预测配对、缺测、时序和随机种子，指定 `ENSO_DATA` 时另检查归档文件的月份与标签。

后续改用另一个指数时，加 `--target-dir targets/ATL3` 等路径。该目录应含 `CMIP5.npy`、`SODA.npy`、`GODAS.npy`，形状分别为 `(2961,12)`、`(100,12)`、`(36,12)`，列为 JFM 至 DJF，行号严格保留原资料次序，单位为 ℃。用 NaN 标记确实缺失的季节，禁止跨模式拼接。独立核实格点覆盖、距平基准和掩膜后再解释各指数。

## 结果约定

- `predictions.csv` 每个有效检验年份和目标季一行，按年份、月份升序。列为 `year,season,month,lead,seed,truth,CMIP5,SODA,SODA_only`。原始 Niño3.4 标签共 408 对。外部目标缺失时按同一掩膜删除三阶段对应记录。
- `summary.csv` 按季计算跨年份 Pearson 相关和 RMSE（℃），末行为 12 个季节指标的等权平均，末行 `n` 为有效配对总数。滑动季节相互重叠，408 对并非 408 个独立样本。
- `CMIP5.pt`、`SODA.pt`、`SODA_only.pt` 存放冻结后的模型参数。`run.json` 记录随机种子、参数、代码校验、训练样本数、逐轮损失、软件版本和 Slurm 作业编号。

多个种子组成集合时，先按同一年份和目标季平均预测，再按季求指标。比较时保持两边年份、月份和种子一致。不确定性评估应按连续年份成块重采样，并在各季和各模型间共享同一批年份。
