# 长时效实验的复现顺序

[假设与评价规则](long-lead-design.md) · [数据与年份](data.md) · [旧模型和 40 成员 CNN](lead-season.md)

下面以单进程循环说明精确的任务集合，方便按本地调度系统拆分。完整训练量较大。服务器上按作业数组分配互斥的任务编号，每项在单核 Slurm 计算节点运行。不要在登录节点运行整组循环。使用独立输出目录，失败的批次留档，后续评分只读取同一版本且完成的运行。

**复核本轮训练用的源码。** 对本页前八节涉及的八组训练任务，已将 2,443 份运行清单中的 11,961 条源文件摘要与[存档版本 27d32ef](https://github.com/Boxin-Byron/climate-index-transfer/tree/27d32ef3b5f282bad15d6da2db8ab984f903958d)逐条比对，全部一致。清单覆盖逐格微调曲线、架构对照、留出成员、集合规模、共享时效、门控、受限微调和统一微调。它们在不同提交下启动，但同一组的训练文件摘要只有一个版本。其后加强了 Python 接口的自定义区间检查。正式运行均沿用原定区间。

**训练和验证的月度边界。** 默认 SODA 开发训练为目标首年行 `[0, 74)`，验证为 `[77, 100)`。三行间隔按目标首年计。训练的最后一个 DJF 包含 1947 年 2 月，验证最早可见输入从 1948 年 1 月开始。以 1871 年 1 月为第 0 月，设训练终点为右开行号 e，验证首行为 v，训练标签最晚延伸到第 12e + 25 月，验证输入最早从第 12v 月开始。若只隔两行，两段会共用两个月。共享、门控、受限微调及统一微调程序的自定义切分接口均据此检查 v ≥ e + 3。

## 1　输入与环境

从仓库根目录执行。先按[运行环境](running.md)完成数据核验和旧矩阵回报。需要 CMIP5、SODA、GODAS 三套原始输入及标签。十个状态变量均从同一套海温场派生，不需要重新下载气压、风或卫星资料。原版 XRO 核验还使用了 xarray 0.20.1 和 pandas 1.4.2。服务器训练环境为 Python 3.9、NumPy 1.21.5、SciPy 1.7.3、PyTorch 2.6.0 CPU。后续脚本和原始输出只在服务器上运行或生成。公开汇总的图表可以在本地重绘。

~~~bash
set -euo pipefail
source .venv/bin/activate
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
sha256sum -c data/verified.sha256
old=runs/lead-v1
grid=runs/lead-scores-v1/grid.npz
root=runs/long-lead-new
mkdir "$root"
~~~

将 old 和 grid 指向[旧矩阵训练及评分](lead-season.md)的运行目录和评分数组。后续代码块共用这三个变量。若分作业执行，在每个作业中重新设定变量与环境，仅在首次创建根目录。独立验证器检查脚本及权重摘要，运行期间不要替换训练源文件。

## 2　振子与独立参考实现

数值实现见 [models/recharge.py](../models/recharge.py)。核验使用[原始仓库的固定修订](https://github.com/senclimate/XRO/blob/d994524918aba576287f9779625228b4413e0268/code/XRO.py)和[作者归档](https://doi.org/10.5281/zenodo.10681114)。外部源码不打包在本仓库。以下是服务器端首次获取该文件的直连命令。只在校验通过后执行。气候资料的直连规则见[数据文档](data.md)。

~~~bash
mkdir -p data/external
ref=data/external/XRO-d994524.py
if [ ! -e "$ref" ]; then
  tmp=$(mktemp "$root/xro.XXXXXXXX")
  curl -q --noproxy '*' --proxy '' --proto '=https' --proto-redir '=https' \
    -fsSL -H 'Accept: application/vnd.github.raw+json' \
    'https://api.github.com/repos/senclimate/XRO/git/blobs/e34431af0d1abf333fe8e867af49afc8c6fae00e' \
    -o "$tmp"
  test "$(git hash-object "$tmp")" = e34431af0d1abf333fe8e867af49afc8c6fae00e
  ln "$tmp" "$ref"
fi
printf '%s  %s\n' d0fac3afa3ae8a1a18e246df9dacf965670bff480dd74338baae4ac20dd631fa "$ref" | sha256sum -c -
python validation/audit_recharge.py --data data --official "$ref" --out "$root/physics"
python scripts/seasonal_dynamics.py --data data --reference "$root/physics" --out "$root/phase"
~~~

核验包括原版与本项目的系数、零噪声轨迹和季均值。物理回报目录还保留两份按年数组，供相位试验与门控预报验证。不要上传这两份数组。

## 3　为什么原模型在长时效退化

**季节与表征。** 首条命令比较在相同时效下预报是否跨春，检验振幅、相关及均方误差分解。特征探针分四片。分片编号从 0 开始，必须使用同一个分片总数。

~~~bash
python scripts/diagnose_calendar.py --grid "$grid" --runs-root "$old" --out "$root/calendar"
for i in {0..3}; do
  python scripts/probe_memory.py --data data --runs-root "$old" --out "$root/probes" --part "$i" --parts 4
done
python scripts/probe_memory.py --summarize --root "$root/probes" --out "$root/probe-scores"
python validation/audit_memory_probes.py --root "$root/probes" --summaries "$root/probe-scores" \
  --grid "$grid" --out "$root/probe-pairs"
~~~

**SODA 迁移曲线。** 只加载预训练权重，留出 1950–1972 年作开发验证。任务 36–827 覆盖全部三个月目标。保留六个时间点的网络权重和训练、验证预测。

~~~bash
for i in {36..827}; do
  python scripts/transfer_curve.py --task-id "$i" --data data --runs-root "$old" --out-root "$root/transfer"
done
python scripts/transfer_curve.py --summarize --data data --runs-root "$old" \
  --out-root "$root/transfer" --out "$root/transfer-scores"
python validation/replay_lead_controls.py --kind transfer --data data \
  --runs-root "$root/transfer" --out "$root/transfer-audit"
~~~

**同预算架构比较。** 原 23 × 12 的矩阵无需重训。仅对七个时效按同一训练方案重新训练五种结构，每种 252 项。一个时效的 36 项中，种子变化最快，其次为目标首月。

~~~bash
for lead in 3 7 12 15 18 21 23; do
  for offset in {0..35}; do
    task=$(( (lead - 1) * 36 + offset ))
    for net in fno_tf drop_tf early_fno cnn_tf ham30; do
      python scripts/lead_controls.py --task-id "$task" --data data \
        --variant "$net" --out-root "$root/controls"
    done
  done
done
python scripts/score_lead_controls.py --grid "$grid" --runs-root "$root/controls" --out "$root/control-scores"
python validation/replay_lead_controls.py --kind controls --data data \
  --runs-root "$root/controls" --out "$root/control-audit"
python validation/audit_budget_stats.py --kind controls --runs-root "$root/controls" \
  --grid "$grid" --scores "$root/control-scores"
~~~

两种重放均支持 --part 和 --parts。分片时每个作业各用不同的 --out，完成后检查分片编号、总数和状态。核验目标为 792 × 6 份迁移曲线权重和 1,260 × 2 份架构对照权重。

**预训练的时段外与成员外检验。** 仅使用 CMIP5。前 48 个任务为原 FNO，中间 48 个为随机失活版，后 48 个为同预算 C30H30。每组按时效、季节和种子编号。

~~~bash
for i in {0..143}; do
  python scripts/member_holdout.py --data data --task-id "$i" --out-root "$root/members"
done
python scripts/member_holdout.py --summarize --out-root "$root/members" --out "$root/member-scores"
python validation/replay_members.py --data data --runs-root "$root/members" --scores "$root/member-scores"
~~~

模拟段留出的独立验证重放第 24 轮的网络状态，核对四组窗口的真值与预报。其他五个时间点只保存了训练时的预测与评价。可独立复算其指标，没有从早期权重重放。

## 4　多时效神经网络

先检查 XRO 训练链路。调试模式只运行一轮，缩小 CMIP5 子集，使用完整的相应 SODA 拟合段，不读取 GODAS。调试输出在单独的 smoke 子目录内，不能用于正式评分。

~~~bash
python scripts/train_horizon.py --data data --variant xro --seed 42 --out-root "$root/test" --smoke
for net in blind shared local state both ro xro shrink linear; do
  for seed in 42 43 44; do
    python scripts/train_horizon.py --data data --variant "$net" --seed "$seed" --out-root "$root/horizon"
  done
done
python scripts/score_horizon.py --grid "$grid" --runs-root "$root/horizon" --out "$root/horizon-scores"
python validation/replay_horizon.py --runs-root "$root/horizon" --data data --out "$root/horizon-replay"
python validation/audit_horizon_stats.py --runs-root "$root/horizon" --grid "$grid" --scores "$root/horizon-scores"
~~~

每个配置保留预训练、开发微调、全段微调三份权重和两套预报。两次微调从同一预训练状态独立开始。评分程序检查 27 份清单，独立重放程序从原始场反推起报窗口，独立统计程序从逐年数组复算分数、配对区间与同时区间。主检验提前 13–23 个月，不在 GODAS 上挑选网络、种子或训练轮次。

## 5　季节对比与集合规模

逐季对比可在训练前省略 --horizon 参数，只对旧预报做一次独立诊断。正式合并的表格仍需三个 XRO 约束成员全部完成。

~~~bash
python scripts/season_interaction.py --grid "$grid" --horizon "$root/horizon" --out "$root/interaction"
~~~

集合规模试验的任务编号按种子优先分组。每个种子对应的四格依次为提前 15 个月的 AMJ 和 DJF、提前 21 个月的 AMJ 和 DJF。每项一次预训练，在第 8 和 24 轮分别保存起点并微调。评分程序重放两个微调终点的权重，检查原三种子与旧矩阵的差异，并枚举所有三个成员的组合。

~~~bash
for i in {0..159}; do
  python scripts/size_control.py --data data --task-id "$i" --out-root "$root/size"
done
python scripts/size_control.py --summarize --data data --grid "$grid" --out-root "$root/size" --out "$root/size-scores"
python validation/replay_size.py --data data --runs-root "$root/size"
python validation/audit_budget_stats.py --kind size --runs-root "$root/size" \
  --grid "$grid" --scores "$root/size-scores"
~~~

[独立权重重放](../validation/replay_size.py)直接读取 GODAS 海洋场，核对 160 个任务的预训练与微调共 640 份权重。[独立统计复算](../validation/audit_budget_stats.py)直接重抽逐年预报并在每次抽样后中心化。架构比较检查 99 行配对和 45 行 SODA 预训练变化。集合规模检验检查 20 行配对和 10 行组合分布。两者都核对选定的范围、随机块索引及区间。

## 6　探索性门控微调

每个分支只需对应种子的 `both` 预训练权重及通过检查的运行清单。无门控对照 `plain` 重现这套模型的两次微调。其余六组联合更新主干和门控层。对每个种子，在同一硬件和 PyTorch 环境下运行，便于和无门控模型数值核对。

~~~bash
for seed in 42 43 44; do
  for net in plain dual static calendar full_only cut_only shrink; do
    python scripts/train_routed.py --horizon "$root/horizon" --variant "$net" \
      --seed "$seed" --out-root "$root/routed" --data data
  done
done
python scripts/score_routed.py --runs-root "$root/routed" --horizon "$root/horizon" \
  --grid "$grid" --reference "$root/physics" --out "$root/routed-scores"
python validation/replay_routed.py --runs-root "$root/routed" --data data \
  --horizon "$root/horizon" --reference "$root/physics" --out "$root/routed-audit"
~~~

重放时独立构造 SODA 两个训练段内的交叉拟合转移及十个连续块，比较原始训练与独立实现的两条物理轨迹。核对全部 21 个任务的两套权重、两套预报和各路混合系数。评分时用同一个三年块索引同时重抽全部模型，避免把共享年份的网络表现当作独立样本。

## 7　探索性迁移诊断

完整的 [XRO 约束预训练](transfer-drift.md)以及预报清单是本节的输入。下列命令不重新训练 CMIP5。每个分支在两套 SODA 训练区间上分别微调，保存早期和末步权重后，统一开始评估。

~~~bash
for seed in 42 43 44; do
  for mode in full labels readout adapter; do
    python scripts/train_anchored.py --horizon "$root/horizon" --mode "$mode" \
      --seed "$seed" --out-root "$root/anchored" --data data
  done
done
python scripts/score_anchored.py --runs-root "$root/anchored" --horizon "$root/horizon" \
  --grid "$grid" --out "$root/anchored-scores"
python validation/replay_anchored.py --runs-root "$root/anchored" --horizon "$root/horizon" \
  --data data --grid "$grid" --scores "$root/anchored-scores" --out "$root/anchored-audit"
~~~

核对 12 项任务的 48 个微调状态、6 个权重中点、冻结参数和四个指定的长时效差值及其区间。`full` 末步应重现主试验 `xro` 的对应预报。`godas_short` 与 `godas_full` 是同一个检验期，分别使用只拟合到 1946 和 1972 目标首年的模型。两者都保留相同的预训练起点。不得用较长训练段的结果回头评价 SODA 留段。

## 8　九种预训练网络的统一微调

[更新次数对照](matched-steps.md)复用第 4 节的 27 份预训练权重。训练只读相应的来源清单和预训练状态，不读取先前回报。每个任务保留早期和末步快照，使用同一随机失活与批次顺序。评分还需要第 7 节的受限微调输出。

~~~bash
for net in blind shared local state both ro xro shrink linear; do
  for seed in 42 43 44; do
    python scripts/train_matched_steps.py --horizon "$root/horizon" --variant "$net" \
      --seed "$seed" --out-root "$root/matched" --data data
  done
done
python scripts/score_matched_steps.py --runs-root "$root/matched" --horizon "$root/horizon" \
  --anchored "$root/anchored" --grid "$grid" --out "$root/matched-scores"
python validation/replay_matched_steps.py --runs-root "$root/matched" --horizon "$root/horizon" \
  --anchored "$root/anchored" --grid "$grid" --data data --scores "$root/matched-scores"
~~~

独立重放需覆盖 108 份微调状态。在两个检验时期，`xro` 的两个快照均应重现第 7 节 `labels`。不含物理预训练约束的五个配置的微调末步应与第 4 节一致。按资料和比较族分别核算 112 项配对及其区间。

## 9　补齐预训练长度与随机失活的两因素对照

本节只需对每个长时效和目标季的每个种子运行一次训练脚本。按[两因素方案](pretraining-duration.md)，396 个任务都计算 `plain08` 和 `drop08`，只有原架构对照未覆盖的七个时效需要补 `drop24`。训练阶段不加载旧预测。汇总阶段从第 3 节架构对照、原矩阵补入已有的 24 轮预测，从第 5、7 节读取四格复现参照和 XRO 的 50 步预报。

~~~bash
for i in {432..827}; do
  python scripts/train_duration.py --task-id "$i" --data data --out-root "$root/duration"
done
inputs=(--runs-root "$root/duration" --original "$old" --controls "$root/controls"
        --size "$root/size" --grid "$grid" --anchored "$root/anchored" --horizon "$root/horizon")
python scripts/score_duration.py "${inputs[@]}" --out "$root/duration-scores"
python validation/replay_duration.py --kind stats "${inputs[@]}" --scores "$root/duration-scores"
for i in {0..7}; do
  python validation/replay_duration.py --kind weights --data data --runs-root "$root/duration" \
    --part "$i" --parts 8
done
~~~

检查原始逐格 CMIP5 训练误差的前八轮、随机失活组的共同前八轮和四格复现实验的逐年预报。完整验收要求核对四张汇总表、全部 272 项配对与分片合计 2,088 份新增权重。汇总与重放都通过之后，再为重绘创建校验清单。只复制四个统计表和校验清单到发布目录。运行目录中的审计记录留在计算环境。

~~~bash
(
  cd "$root/duration-scores"
  set -o noclobber
  sha256sum cells.csv paired.csv seeds.csv summary.csv > checksums.sha256
)
~~~

## 10　可公开的输出

只发布已复核的汇总表、图和实现。中间目录中的逐年预报、源文件、权重、原始字段和日志均留在计算环境。若重新训练产生不同结果，应明确新批次和代码版本。旧图只接受其对应的汇总表，不能用新输出覆盖已发布图表。

使用 NumPy 与 Matplotlib 即可在仓库根目录从公开表重绘诊断图。以下命令以新的独立目录为例。

~~~bash
python scripts/plot_memory.py --input results/nino34/calendar --out runs/calendar-fig-new
python scripts/plot_generalization.py --root results/nino34 --out runs/generalization-fig-new
python scripts/plot_season_interaction.py --input results/nino34/season_interaction/season_profiles.csv --out runs/season-fig-new
python scripts/plot_transfer_steps.py --input results/nino34/anchored/bands.csv --out runs/transfer-fig-new
python scripts/plot_holdout.py --input results/nino34/member_holdout --out runs/holdout-fig-new
python scripts/plot_architecture.py --input results/nino34/lead_controls --out runs/architecture-fig-new
python scripts/plot_matched_transfer.py --input results/nino34/matched_steps --out runs/matched-fig-new
python scripts/plot_duration.py --input results/nino34/duration --out runs/duration-fig-new
~~~

~~~bash
python -B -m unittest discover -s models -p 'test_*.py'
python -B -m unittest discover -s tests
python -B scripts/check_public.py
~~~
