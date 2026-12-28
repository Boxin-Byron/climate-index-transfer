# 地理双支路模型的开发验证

[第四轮训练约定](PLAN.md) · [设计与参数推导](../ocean_cell/DESIGN.md) · [第三轮核查](../results/ocean_cell/README.md)

输入是同一份已核验 CMIP5 和 SODA 海温档案。只执行开发研究。所有示例从仓库根目录运行，使用计算节点上的 Python 环境。原始资料、模型、逐年数组和签收清单均在服务器保存。不要向版本库提交工作目录。

## 一条网络能看到什么

![Geographic model](../docs/geo-architecture.svg)

三种网络都先在原 5° 网格上处理两种温度。原海温不会直接拼到 Transformer 或预测层。每条支路提供四个通道，前两个为不带可学习权重的温度空间变换，后两个由卷积、复谱混合或区域注意力学习。将末月和两次月差组成 24 维表示，邻域 Transformer 只沿共同湿格的边界交换信息，经低秩投影得到 16 维区域特征和一个标量预报。图中参数量按实现逐张量核对。

| 文件 | 职责 |
|:--|:--|
| [grid.py](grid.py) | 302 个地理块、周期经度和共同湿边。八个地理区域中 Niño3.4 与东西区有意重叠 |
| [models.py](models.py) | 卷积和第二支路、月差、三头邻域注意力、65 参数的读出层 |
| [contract.py](contract.py) 与 [train.py](train.py) | 训练清单、按成员接窗、独立网络、源权重和内层迁移 |
| [select.py](select.py) 与 [独立重放](../validation/replay_geo_inner.py) | 配对三年块的一个标准误规则、从原始月份和权重独立复算 |
| [assess.py](assess.py) 与 [attribution.py](attribution.py) | 封存 70 年拟合的读出，评估 23 年开发预报和各条路径的响应 |
| [branch_stats.py](branch_stats.py) | 分开衡量预报改变的大小、误差损失、条件扰动及不确定性 |

## 内层流程

先在计算节点核对依赖和合成场。使用单线程进程。执行环境为 PyTorch 2.6 CPU 与 NumPy 1.21。每次实验使用独立的新目录。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
RUN=runs/geo-example
python -B -m unittest discover -s tests -p 'test_*geo*.py' -v
python -B -m ocean_geo.contract --root "$RUN" --data data
PROTOCOL=$(cat "$RUN/protocol.sha256")
```

每个阶段先检查资源和实际计算节点。把下方批量调用分散到不同队列，每个节点只启动一个作业。每个作业显式申请单节点、单任务、相应 CPU 数和内存。每个工作进程使用一个 CPU 线程。按同一阶段的总批次数设置 `PARTS`，各批次 `PART` 从 0 连续编号到 `PARTS-1`，同一个编号只运行一次。提交后核对实际节点。若需恢复失败批次，保留批次编号和总数，先排除原作业仍在运行，再加 `--resume`。已经签收的记录禁止覆盖。

```bash
python -B -m ocean_geo.train --root "$RUN" --data data --protocol "$PROTOCOL" \
  --workers "$WORKERS" --part "$PART" --parts "$PARTS"
```

全部训练退出且检查完成数后，依次执行一次选型和独立验证。复核包括所有 7,920 份预训练检查点、内层 50 个拟合年和 15 个验证年、17 维岭修正、配对年块重抽和九个分段选择。复核通过后签署 `inner_review`。先公开选择再评估外层，三组均完整保留。

```bash
python -B -m ocean_geo.select --root "$RUN" --data data
python -B -m validation.replay_geo_inner --root "$RUN" --data data
SELECTION=$(cat "$RUN/selection.sha256")
```

## 外层流程

通过完整 SODA 源档摘要验证后，仅将截断至 1944 目标首年的数据交给重拟合程序，修正只适用于内层已选迁移的格，其他格的修正严格为零。每个批次执行一次 `refit`，然后全体只执行一次 `freeze`。每个批次再执行一次 `predict`，最后全体只执行一次 `close`。批次的总数可以因阶段而异。

```bash
python -B -m ocean_geo.assess refit --root "$RUN" --data data --selection "$SELECTION" \
  --workers "$WORKERS" --part "$PART" --parts "$PARTS"
python -B -m ocean_geo.assess freeze --root "$RUN"
FREEZE=$(cat "$RUN/freeze.sha256")
python -B -m ocean_geo.assess predict --root "$RUN" --data data --selection "$SELECTION" \
  --freeze "$FREEZE" --workers "$WORKERS" --part "$PART" --parts "$PARTS"
python -B -m ocean_geo.assess close --root "$RUN"
```

`local` 与 `second` 分别指共同局地卷积支路和第二支路。各支路的 `physical` 与 `learned` 分别错移最前、最后两个通道。`conditional` 只错移本支中未被另一支的线性岭回归解释的部分。投影按 70 个拟合年的各地理块单独估计，不使用目标标签或验证年份。条件扰动仍可能生成不自然的组合，只是对冗余的敏感性核查。

热状态诊断沿用[基于两种海洋场的物理定义](../ocean/PHYSICS.md)，不引入外部输入。保持 SSTa 不变，对三帧 T300a 同时加减 0.2 ℃ 乘以同一空间形状。第一种是赤道太平洋一致增温，另一种为西暖东冷、面积均值为零、均方根为 1 的东西再分布。预报的中心差商除数为 0.4 ℃。末输入月 Niño3.4 粗格温度的湿面积平均作为持续性参照。

## 独立重放与汇总

外层重放采用四个互不重叠的分片。在不同队列的物理节点上执行一次各分片的 `run`，待四份完成后再执行一次 `close`。重放使用独立的原始月份索引、增广最小二乘、特征错移和区域权重，不重新训练。

```bash
python -B -m validation.replay_geo_outer run --root "$RUN" --data data \
  --workers "$WORKERS" --part "$PART" --parts 4
python -B -m validation.replay_geo_outer close --root "$RUN" --parts 4
```

对照限于第三轮已归档的同一 SODA 开发期，`PREVIOUS` 指向其签收目录，所需选择摘要见[开发核查记录](../results/ocean_cell/AUDIT.md)。不读取历史预报。不具备受控训练档案的读者仍可使用公开统计表复核汇总和图中数字。

```bash
python -B -m ocean_geo.report --root "$RUN" --previous "$PREVIOUS"
python -B -m validation.check_geo_scores --root "$RUN" --previous "$PREVIOUS" --data data
```

对照项 `_previous` 为第三轮各模型原先选定的第 1 轮、零迁移。 `_source` 固定本次各格所选的预训练权重，保留未经 SODA 岭修正的预报。 `zero` 表示零距平，其相关系数无定义。 `persistence` 表示末月粗格海表温度持续不变。

强暖和强冷按每个目标季在 70 年拟合段的均值加减 1.5 倍总体标准差分别界定。外层按这些阈值归类，使用相对于拟合期季节均值的偏离量。暖事件用正方向，冷事件取反。先在格内平均，再在有事件的格间等权平均。报告目标窗口数和季节覆盖。三月窗口有重叠，不能把窗口数当成独立 ENSO 事件数。

## 从公开统计重画图

这两条命令仅需公开 CSV 和 Matplotlib、NumPy。输出目录可以相同，已有同名文件时程序停止。

```bash
python -B -m scripts.plot_geo_skill --root results/ocean_geo --out geo-figures
python -B -m scripts.plot_geo_branches --root results/ocean_geo --out geo-figures
```

凡使用“模型减对照”的技巧比较，负的 ΔRMSE 表示新模型误差更小。凡使用“错移减正常”的支路诊断，正的 ΔRMSE 表示破坏这条路径后误差更大。四种移位各自算分后再平均。两类数字不作相加。
