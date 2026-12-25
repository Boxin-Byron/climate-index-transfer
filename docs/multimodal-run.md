# 联合试验复现顺序

使用[服务器环境](running.md)，从项目根目录执行。资料获取与模型计算分开，所有实数场、年度预报、拟合参数和日志都留在服务器。训练和评分在 Slurm 计算节点运行。示例中的输出目录必须是新目录。预报主干、两类输入和校验程序分别在[实验索引](experiments.md)列出。

## 1　校验来源和处理输入

原始海温数据来自项目已有存档。按[数据说明](data.md)准备气压、卫星 OLR 与站点 SOI。按[物理来源](physical-sources.md)在服务器直连获取 35 个年度风场与 35 个年度 EN4 压缩包。核对公开的[年度文件摘要](physical.sha256)，若上游产品修订，原数据和新版本分批保留，勿混用。

```bash
source .venv/bin/activate
umask 077
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p runs logs
sha256sum -c data/verified.sha256
(cd data/external && sha256sum -c ../../docs/physical.sha256)
python -B scripts/multimodal_fields.py --data data --audit-csv results/nino34/source_audit.csv --out runs/mm-fields-v1
python -B scripts/physical_fields.py --data data/external --out runs/physical-fields-v1
python -B validation/audit_source_fields.py --data data --fields runs/mm-fields-v1/fields.npz --physical-fields runs/physical-fields-v1/fields.npz
```

最后一条命令从年度资料重新计算区域权重、经纬顺序、输入月份和目标。需通过 408 个目标窗口、各 410 个月度输入和 12,480 个有效风日的检查。风场的 31 日定长存储中，超出真实月长的 1,840 个经带位置标记为空，不参与均值、标准差、卷积或池化。

## 2　跨季预训练与微调

先分别运行种子 42、43、44。每套主干共用全部 12 个目标季。预训练和微调没有使用 GODAS 或气象输入。最小运行使用 `--smoke` 及独立输出目录，不会产生可供正式下游加载的权重。

```bash
for seed in 42 43 44
do
  python -B scripts/pooled_ocean.py --seed "$seed" --data data --threads 1 --out "runs/pooled-v1/S$seed"
done
```

启用联合模型前，检查三套主干的训练资料摘要与 `data/verified.sha256` 相同，`run.json` 均为正式完成，且 `load_frozen` 能严格加载对应的 `post.pt`。另需[全时效矩阵](lead-season.md)中提前 7 个月的 36 个分月模型结果作为同期外部参考。无需用其他目标季的分数选择模型。

## 3　年度滚动试验

正式任务号从 0 至 161，计算式为 `(Y-2000)*9 + (s-42)*3 + (a-101)`。Y 是目标首年，s 为海洋种子，a 为新增模块初值。下面示例在 Slurm 计算节点执行一个数组元素。提交时根据可用资源限制并发。仅省略物理输入时会进入早期 14 组模式，正式评分要求完整的 25 组。

```bash
python -B scripts/multimodal_train.py \
  --task-id "$SLURM_ARRAY_TASK_ID" --threads 1 \
  --fields runs/mm-fields-v1/fields.npz \
  --physical-fields runs/physical-fields-v1/fields.npz \
  --pooled runs/pooled-v1 --out-root runs/mm-v1
```

每个任务以同一训练折和同一冻结主干拟合 25 组。第 20、60、120 次更新后分别保存状态。日志中的 `train_losses` 是产生该次更新的前向损失，不能当成更新后权重的重放损失。完成后每目录有 75 份状态以及 912 行预测，其中包含 12 行未加适配器的参考预测。保存完成前不读取检验年的海温特征做预测。不得将 `--smoke` 运行或部分年度结果并入正式表格。

## 4　评分与独立验证

```bash
python -B scripts/multimodal_score.py \
  --runs-root runs/mm-v1 --reference runs/lead-v1 --out runs/mm-scores-v1
python -B validation/replay_multimodal.py \
  --runs-root runs/mm-v1 --pooled runs/pooled-v1 \
  --fields runs/mm-fields-v1/fields.npz \
  --physical-fields runs/physical-fields-v1/fields.npz \
  --scores runs/mm-scores-v1 --threads 1
python -B validation/audit_joint_contrasts.py \
  --runs-root runs/mm-v1 --reference runs/lead-v1 \
  --scores runs/mm-scores-v1 --out runs/mm-diagnostics-v1
```

重放可用 `--shard-count 4 --shard-index i` 分片，其中 i 从 0 到 3。必须所有分片通过，合计 162 个任务、12,150 份状态及 147,744 行预测。原始海洋参考在不同适配器初值下重复，计分只算 3 个独立的主干成员。统计表的 `ALL` 是 12 季指标的等权平均。外部分月模型另由分时效验收脚本重放。

最后一条命令以年份频数矩阵和加权矩独立计算差值及区间，核对配对表的全部 1,170 行。只有通过核对后才生成[同时区间与分期汇总](physical-sources.md)。

只同步 `qc.csv`、`metrics.csv`、`paired.csv`、`stability.csv`、`familywise.csv` 和 `periods.csv` 的脱敏汇总。原始资料、逐年预报、模型与指纹审计原件留在服务器。在仓库根目录用 `python -B scripts/plot_multimodal.py` 从发布的汇总表重绘图形。该入口拒绝带有合成测试标记的资料。
