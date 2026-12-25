# 追加诊断　保留每个目标季的海洋基准

## 为什么需要这个对照

在看到[联合试验的汇总](../results/nino34/multimodal/)后，发现比较的起点发生了变化。固定 2000–2017 年、提前 7 个月预测 DJF，按季单独训练的海洋模型 RMSE 为 0.5841 ℃，跨季共享的未适配海洋模型为 0.7772 ℃。比较两者时，训练池、模型参数、更新次数和季节表示都发生了变化。这个差距不能归给新增资料。

本页在追加拟合前记录一次**事后提出的敏感性试验**。问题是保留原分季海洋预报作为起点后，新增资料相对于仅适配海洋的增量是否变化。它不替代原来的 25 组对照，也不构成独立年代检验。相同试验应用到 12 个目标季，不能只报告冬季。

## 改动范围

令 P 为同一海洋种子、目标季独立训练的 FNO + Transformer 微调预报，z 为跨季海洋主干对三个月输入的编码。f 为冻结的跨季时间 Transformer 和回归头。A 为原联合模块。原模型直接预测 $f(A(z,x))$。新增试验的预测为

$$
\hat y=P+\big[f(A(z,x))-f(z)\big].
$$

两套海洋主干保持冻结。方括号内的差用摄氏度表示。这样可以在不同目标季之间共享新增模块，同时不要求 12 套独立训练的 FNO 隐藏通道具有相同含义。气象分支仍与跨季海洋特征交互，分季网络仅提供固定预测起点。

适配器在本试验中重新初始化和训练。初始增量必须为零。训练损失就是新预测与真实目标的 MSE，梯度通过 $f(A(z,x))$ 返回适配器，P 和 $f(z)$ 均不参与反向传播。不能直接平移旧试验的最终预测。

## 预先确定的比较

- 重跑仅海洋适配、气压与卫星联合、加入逐日风与盐度的完整扩展，以及两组对应的训练期错年对照。保留原始分季基准，检验年从不移位。
- 数据、初值、样本、标准化、优化器和训练步骤与[联合试验](multimodal.md)及[物理来源扩展](physical-sources.md)完全一致。每个年度折交叉 3 个主干种子和 3 个适配器初值，保留第 20、60、120 步，主结果为第 60 步。
- 重新计算 12 季等权平均 RMSE，报告气压与卫星联合减仅海洋适配、完整扩展减气压与卫星联合、完整扩展减仅海洋适配三组差值。对每组再算**新起点的差值减原起点的差值**。这一对照检验增量是否对海洋起点敏感。保留两组错年对照、相对原始分季预报的差及逐季结果。
- 所有差值以年度为共同抽样单位，三年循环块重采样 10,000 次，随机种子 20261225。同步抽取所有方法和目标季，先求逐季 RMSE 再平均，避免把季节当作独立年份。单列的季节差异仅作探索性分析。
- 该诊断只改变海洋预报起点和随之改变的训练残差。它无法单独识别聚合训练、更新次数、日历条件或每种资料的因果贡献，且不等于对 12 套分季模型各自进行端到端多模态训练。

## 复现与核验

沿用[联合试验的输入及冻结主干](multimodal-run.md)。在计算节点上运行下列第一条命令，任务号和原试验一致，共 162 项。全部完成后再按顺序评分和核验。输出选择新目录。

```bash
python -B scripts/seasonal_residual.py \
  --task-id "$SLURM_ARRAY_TASK_ID" --threads 1 \
  --fields runs/mm-fields-v1/fields.npz --physical-fields runs/physical-fields-v1/fields.npz \
  --pooled runs/pooled-v1 --reference runs/lead-v1 --out-root runs/residual-v1
python -B scripts/score_seasonal_residual.py \
  --runs-root runs/residual-v1 --pooled-runs runs/mm-v1 \
  --reference runs/lead-v1 --out runs/residual-scores-v1
python -B validation/replay_seasonal_residual.py \
  --runs-root runs/residual-v1 --pooled runs/pooled-v1 --reference runs/lead-v1 \
  --fields runs/mm-fields-v1/fields.npz --physical-fields runs/physical-fields-v1/fields.npz \
  --scores runs/residual-scores-v1 --threads 1
python -B validation/audit_residual_pairs.py \
  --runs-root runs/residual-v1 --pooled-runs runs/mm-v1 --scores runs/residual-scores-v1
```

分季参考文件包含拟合期与检验期，按月、按种子验摘要。重放每个检查点，核对 162 项任务、2,430 份网络状态、31,104 行预测和 208 行汇总指标。交互表的两套差值必须使用同一批重采样年份逐次相减，不能用两个区间的端点相减。

## 事后可比性核查

三类预测均完成后，用原气象订正的日历掩膜重新评分，不再训练。该检查只用于解释[两种有效样本量](../results/nino34/seasonal_residual/README.md)，不替代原定的全部年份结果。仅比较提前 7 个月的各季预报。18 个年度索引在重抽样时保留缺测位置，沿用订正方案的随机种子 20260417 和三年循环块。

```bash
python -B validation/match_lead7.py \
  --atmosphere runs/lead-aux-v1/yearly_arrays.npz \
  --pooled-runs runs/mm-v1 --residual-runs runs/residual-v1 --out runs/match-v1
```
