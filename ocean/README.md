# Ocean-only Niño3.4 experiment

[研究计划与验收条件](../PLAN.md) · [海洋热记忆与物理解释](PHYSICS.md) · [数据及模型接口](CONTRACT.md) · [物理检验](DIAGNOSTICS.md) · [独立重放与配对检验](VERIFICATION.md) · [历史工作](../HISTORY.md)

本目录从资料读入开始，独立实现第一阶段。分析对象只有 Niño3.4。运行时不导入旧实验目录或使用此前训练的权重。固定三个观测月和两个海洋温度距平通道，逐次起报同时输出提前 2–23 个月的 22 个三个月平均指数。月、年与格点的原点见 [CONTRACT.md](CONTRACT.md)。

## 模型与实际计算

![三个月双变量输入、逐格融合、轴向时空注意力和独立残差 CNN 的实际实现](../docs/ocean-architecture.svg)

[放大查看网络图](../docs/ocean-architecture.svg) · [频谱运算的数值检查](NUMERICS.md)

| 名称 | 第二空间路径或对照 | 三个月模型的实数参数当量 |
|---|---|---:|
| A | 经纬网格上的傅里叶谱混合 | 289,609 |
| B | 海区分组由当前海温和位置共同决定 | 289,369 |
| C | 独立局地卷积 | 289,245 |
| Hu | [残差 CNN](https://doi.org/10.1029/2021GL093531)的统一多时效版本 | 291,841 |
| S | 仅当开发期触发。位置决定分组，海温仍提供各组的内容 | 288,345 |

A/B/C/S 共用结构和同初值的第一空间路径与读出层，分别独立训练。复数权重的实部、虚部分开计数。Hu 采用历月、时效条件化和统一的 22 个输出，报告时需与原论文区别开来。Hu 与三个候选的最大参数差小于 1%，卷积与多轴注意力的运行成本仍显著不同。

## 从新的运行目录复现

公开仓库不带原始资料。先按[资料定义](../docs/data.md)核对来源，在集群上准备 data/verified.sha256、[清单](../docs/zenodo-4646653.json)对应的三个输入文件和三套三月标签。复现 Ham 另需在服务器初始化 [DL_ENSO 子模块](../.gitmodules)。该子模块以固定提交保存作者的 40 成员组合预报。已存在且校验正确的文件无需再次下载。新增大文件仅在服务器直连获取。

以下命令均在仓库根目录、Slurm 分配的计算节点内使用。运行前激活服务器环境。示例为 Bash，串行循环说明任务集合。真实运行各模型与初值各占一个独立计算任务，可由作业数组并行，必须在相应的全部目录完成后才运行下一步。请使用全新的 RUN 名称。输出路径不属于 Git。

```bash
set -euo pipefail
umask 077
source .venv/bin/activate
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
RUN=runs/ocean-new
mkdir "$RUN"

python -B -m unittest discover -s tests -p 'test_ocean_*.py'
python -B -m ocean.data --data data --out "$RUN/checks"
python -B -m ocean.train --stage bench --model A --threads 4 --bench-steps 8
```

### 开发和选型

```bash
models=(A B C Hu)
for model in "${models[@]}"; do
  for seed in 42 43 44 45 46; do
    python -B -m ocean.train --stage develop --months 3 --model "$model" \
      --seed "$seed" --threads 4 --root "$RUN" --data data
  done
done

status=0
python -B -m ocean.select --root "$RUN" || status=$?
if [ "$status" -eq 3 ]; then
  models+=(S)
  for seed in 42 43 44 45 46; do
    python -B -m ocean.train --stage develop --months 3 --model S \
      --seed "$seed" --threads 4 --root "$RUN" --data data
  done
  python -B -m ocean.select --root "$RUN"
elif [ "$status" -ne 0 ]; then
  exit "$status"
fi
python -B -m ocean.replay --stage selection --root "$RUN"
```

`develop` 为每个随机种子单独保存第 4、8、12 轮的模拟预训练检查点。SODA 每个检查点重开优化器，开发验证使用同一段历史。开发任务可在相同版本、配置和资料下从已写完的轮次加 `--resume` 恢复。若在开发期微调中断，重新执行该任务的微调。保留失败记录，禁止覆盖完成的作业。

### 补充检查微调是否过拟合

这一项在开发期增加，独立于选型和晋级。为避免拟合损失中的随机失活和滚动平均干扰判断，按原随机轨迹重放 SODA 微调。在每个检查点用同一组固定权重、关闭随机失活，分别计算拟合期和验证期逐格 RMSE。重放必须逐点复现原验证预报。详见[复核定义](VERIFICATION.md)。

```bash
for model in "${models[@]}"; do
  for seed in 42 43 44 45 46; do
    python -B -m ocean.learning replay --root "$RUN" --data data \
      --model "$model" --seed "$seed" --threads 4
  done
done
python -B -m ocean.learning summarize --root "$RUN" --out "$RUN/learning_summary.csv"
```

每组单初值重放只依赖该组完成的开发文件。汇总要求选型已经确定，所有入表模型和初值重放齐全。各列的标准差描述五次初始化的离散程度，不能代表年代抽样误差。

### 最终拟合和历史回报

```bash
for model in "${models[@]}"; do
  for seed in 42 43 44 45 46; do
    python -B -m ocean.train --stage refit --months 3 --model "$model" \
      --seed "$seed" --threads 4 --root "$RUN" --data data
  done
done
python -B -m ocean.evaluate freeze --root "$RUN"
grep GODAS data/verified.sha256 | sha256sum -c -
python -B -m ocean.evaluate predict --root "$RUN" --data data \
  --ham third_party/DL_ENSO --threads 4 --batch-size 32
python -B -m ocean.replay --stage final --root "$RUN" --data data \
  --ham third_party/DL_ENSO --ham-ref results/Ham_scores.json \
  --ham-cells-ref results/nino34/grid/cells.csv --threads 4 --batch-size 32
python -B -m ocean.score --root "$RUN" --out "$RUN/scores"
python -B -m ocean.check_scores --root "$RUN"
```

选型锁定后，重训从选中的 **CMIP5** 检查点恢复，用完整可用 SODA 运行固定步数。不要加载开发期微调后的权重继续训练。保存所有成员，先平均五个初值的逐年预测，再跨年统计。程序单独读取原作者存档，按年、目标季和提前量一一核对。原作者提前一个月使用双月目标，本试验不将该行并入主表。

### 物理诊断和复核

```bash
for model in "${models[@]}"; do
  for seed in 42 43 44 45 46; do
    python -B -m ocean.perturb --model "$model" --seed "$seed" \
      --root "$RUN" --data data --threads 4 --batch-size 32
  done
done
python -B -m ocean.diagnose --root "$RUN" --out "$RUN/diagnostics"
python -B -m ocean.analogs --root "$RUN" --out "$RUN/analogs"
python -B -m ocean.check_physics --root "$RUN"
python -B -m ocean.release --root "$RUN" --out "$RUN/metadata"
python -B -m ocean.domains --root "$RUN" --data data --out "$RUN/domains"
python -B -m ocean.plots --root "$RUN" --out "$RUN/figures"
```

热储量代理、东西对比扰动和跨年替换只在冻结后计算。H 与 S₀ 均为 5° 海格统计量，其定义不替换原始预报标签。不能将改变模型输入后的响应解释成对海洋施加真实加热的效果。Ham 仅能比较历史预报及其关联，不具备同一套受扰动输入下的可调用权重。

## 复核与发布

`ocean.replay` 从原始记录重新构造预报输入，独立校验选择和冻结结果。`ocean.check_scores` 与 `ocean.check_physics` 分别独立核算统计量和物理量。新旧工作可由模块路径和版本定位。发布范围仅含代码、可审计的脱敏摘要和图。气候场、预报序列、逐年配对、运行日志及权重仅留集群。

在不读取任何气候场的情况下，可用公开汇总表重绘三张图。

```bash
python -B -m ocean.plots --root results/ocean --out runs/replot-ocean
```
