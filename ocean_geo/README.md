# 地理双支路模型的开发验证

[第四轮训练约定](PLAN.md) · [设计与参数推导](../ocean_cell/DESIGN.md) · [第三轮核查](../results/ocean_cell/README.md)

输入是同一份已核验 CMIP5 和 SODA 海温档案。只执行开发研究。所有示例从仓库根目录运行，使用计算节点上的 Python 环境。原始资料、模型、逐年数组和签收清单均在服务器保存。不要向版本库提交工作目录。

## 一条网络能看到什么

![Geographic model](../docs/cell-proposal.svg)

三种网络都先在原 5° 网格上处理两种温度。原海温不会直接拼到 Transformer 或预测层。每条支路提供四个通道，前两个为不带可学习权重的温度空间变换，后两个由卷积、复谱混合或区域注意力学习。将末月和两次月差组成 24 维表示，邻域 Transformer 只沿共同湿格的边界交换信息，经低秩投影得到 16 维区域特征和一个标量预报。图来自训练前设计，以下代码实现本次开发模型。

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
python -B -m unittest discover -s tests -p 'test_geo_*.py' -v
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

重拟合只访问截断至 1944 目标首年的 SODA，修正只适用于内层已选迁移的格，其他格的修正严格为零。每个批次执行一次 `refit`，然后全体只执行一次 `freeze`。每个批次再执行一次 `predict`，最后全体只执行一次 `close`。批次的总数可以因阶段而异。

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
