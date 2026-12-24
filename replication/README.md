# 中期 CNN 实验复算

从仓库根目录执行以下命令。第一条仅需 NumPy，逐项核对 144 份 JSON、[逐成员指标](../results/lead07_ensemble/members.csv)和[集合汇总](../results/lead07_ensemble/summary.csv)。第二条复核误差分解及同步分块重抽样，第三条检查单独保存的冬季模型预测。三者默认均只读，不加载权重，不训练，不访问网络。

```bash
python replication/check_defense_numbers.py
python replication/analyze_ensemble.py
python replication/verify_winter.py
```

**验收值**　GODAS 1984–2017 年，共 12 个以首月标年的三月季节，每季 34 年。每季的 4 种网络宽度各用 3 个种子。先平均 12 个成员的预测，再按季计算相关系数和均方根误差，最后对 12 季等权平均。

| 训练阶段 | 平均 r | 平均 RMSE（℃） |
|---|---:|---:|
| CMIP5 预训练后 | 0.727163 | 0.605578 |
| SODA 微调后 | 0.730909 | 0.624129 |
| Ham 等公开集合，仅完整模式 | 0.738051 | 0.617712 |

快速检查用同一季各 JSON 内保存的 `truth` 互校；原始观测、原作者预测和权重重放分别独立检查。原复现使用 5,000 次配对重抽样，随机种子为 42。[独立审核](../validation/独立复核.md)使用 10,000 次，随机种子为 20261224。两者均以年份为块，同步抽取所有季节和方法。

## 完整复核与可选依赖

[仓库依赖声明](../pyproject.toml)包含 NumPy 和 SciPy，额外依赖按下表选择。NetCDF 放在 `data/`。数据及衍生数据仅保存在课题组服务器上，大文件必须使用服务器直连。以下命令均在具备相应资料的环境执行，不会自行下载文件。

| 命令 | 输入与可选依赖 |
|---|---|
| `python replication/check_defense_numbers.py --full` | 读取 GODAS 的 `12mon` 和 `12mn_3mv` 两份标签，以及 `third_party/DL_ENSO` 子模块中提前 7 个月的公开预测。核验原作者指标和持续性基线。 |
| `python replication/analyze_ensemble.py --full` | 加入同一子模块和 GODAS 三月标签。加 `--out runs/lead7-review --plot` 另存成员表与图，绘图需要 `plots`。 |
| `python replication/check_ham.py` | 需要 `archive` 中的 openpyxl、GODAS 的两月与三月均值标签、子模块中 1–23 个月的预测。默认使用 `data/reference/` 下唯一的 xlsx 原始表，工作表名为 `2b`，可用 `--reference FILE.xlsx` 指定。 |
| `python replication/ocean_diagnostics.py` | 读取 GODAS 输入场和原标签，打印 4–6 月 SST、T300 与冬季指数的相关。 |
| `python replication/verify_winter.py --weights results/winter_C30H30.pt --with-ham` | 需 `train`、GODAS 和本地可信权重。去掉 `--with-ham` 可省略第三方预测。 |
| `python validation/audit_ham.py` | 独立检查 CMIP5、SODA、GODAS 的场、标签、年份、分段和集合得分。加 `--fields-only` 仅检查场及标签。 |
| `python validation/replay_centering.py` | 需 `train`、GODAS 及与 144 份 JSON 同名的本地可信 `.pt` 权重。重放固定权重，比较不同气候基准。 |
| `python replication/check_deepenso.py --device cpu` | 需 `deepenso`。仓库收录了[作者发布的代码](https://doi.org/10.5281/zenodo.20254647)，`third_party/DeepENSO/` 下应有 `DeepENSO/`、`NeuralOTA/`、`XRO_Coupler/`。仅用随机权重和全海洋掩膜检查形状及指数运算，不评价预报技巧。 |

可用 `--help` 查看数据、代码和输出路径选项。具有 `--out` 选项的分析脚本仅在显式指定新目录时写入。已有目录和 `results/` 下的路径均受保护。验证脚本始终只读。原始数据与权重未随仓库分发。

## 重训入口

以下入口仅在显式传入 `--out 新目录` 时运行。先确认所需依赖、数据和计算资源，集群上应通过调度系统运行。

- `ham_gpu.py` 需 `train`，运行一个 DJF 的 C30H30 成员，支持 `--device cpu` 或 `cuda`。
- `ensemble.py` 需 `train` 及 CUDA，默认 144 个成员，每个成员预训练 700 轮、微调 20 轮。加 `--with-ham` 录入原作者参考列。可在新运行目录放置 `PAUSE` 暂停，移走后用原参数加 `--resume` 恢复，跳过已写出 JSON 的成员。仅恢复本脚本创建且配置相符的目录。
- `run_ham.py` 需 `ham` 和可信的 Ham 子模块。它在 CPU 上执行原始 TensorFlow 模板，默认预训练 5 轮用于程序检查，完整设置用 `--epochs 700`。可设置 `--lead 7 --season 12`，季节编号为 1–12，对应 JFM–DJF。

复现脚本保留了原模板按固定顺序丢弃 CMIP5 尾批的行为。预训练的 2,961 行每轮实际用 2,800 行，不应把此设定沿用到新的多指数实验。
