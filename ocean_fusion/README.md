# 三个月海温场的逐格预报

[训练前的判断规则](PLAN.md) · [数据定义](../docs/data.md) · [进度](../STATUS.md)

代码使用 PyTorch CPU，目标为存档的三个月平均 Niño3.4。程序不下载数据。所有实际数据、权重、逐年输出和日志仅保留在服务器。运行目录必须是新路径，不能指向代码或资料目录。

## 1　合成样本与单格试运行

在仓库根目录使用已核对的环境。下面所有接触海温档案、模型训练或回放的命令在 Slurm 计算节点运行。每项试运行最多 4 个核，U、T 分开提交到不同队列及节点。用同一版代码和同一路径配置。PILOT、PROOF、SCREEN 为本次独立的输出目录，DATA 为既有档案目录。

~~~bash
python -B -m unittest discover -s tests -p 'test_fusion*.py' -v
python -B -m ocean.data --data "$DATA" --out "$PILOT/archives"
python -B -m ocean_fusion.pilot --kind U --data "$DATA" --out "$PILOT/U" --threads 4
python -B -m ocean_fusion.pilot --kind T --data "$DATA" --out "$PILOT/T" --threads 4
~~~

两个作业结束后独立核对初值、逐步记录、原档案年月、训练输入尺度和权重响应。校验 T 时用反向模式导数与正式前向模式切向比较。技术记录只针对拟合段。

~~~bash
python -B -m validation.fusion_pilot --root "$PILOT" --data "$DATA" --out "$PROOF"
~~~

## 2　分批执行 CMIP5 源筛查

仅通过审查的单格记录可生成本次筛查协议。先运行一次 prepare，记录打印出的协议摘要 PH。之后不移动输入、替换代码或修改选停规则。

~~~bash
python -B -m ocean_fusion.source prepare --root "$SCREEN" --data "$DATA" \
    --pilot "$PILOT" --proof "$PROOF"
~~~

每个节点仅一个单任务监督进程，工作进程各单线程。PART 从 0 起，必须覆盖同批次 0 至 PARTS−1 的所有编号。WORKERS 不得大于分配核数、分片内的组数或单节点工作进程上限。批次仅按目标季首月切分，不按单个模型提交作业。以下是只执行 12 月开始目标季的一批。其余月份在单独批次以相同方式指定，每个批次分别覆盖所有分片。分组内按相同的时效、目标季和初值覆盖所有对应模型。长时效另含西区路径对手。

~~~bash
python -B -m ocean_fusion.source train --root "$SCREEN" --data "$DATA" --protocol "$PH" \
    --seasons 12 --part "$PART" --parts "$PARTS" --workers "$WORKERS"
~~~

中断时确认没有原进程仍在写入后，用完全相同的分片参数追加 --resume。通过收据和权重核验的完整轨迹会保留。未完成的轨迹单独归档后从初始状态重新训练，禁止只保留有利结果。

## 3　完成一批后的独立技术复算

在该批次全部分片正常结束后，分开提交一次只读计算。用与训练相同的工作环境、单线程，OUT 指向筛查目录和数据目录之外的全新目录。复算程序核对原始 36 个月行窗、档案摘要、日历、配对初值和每份权重。预先固定每个快照抽查一批 16 条输出，交替覆盖拟合期和后期。首个冬季批次应有 110 条轨迹、880 份训练快照和 14,080 个复算点。累计更新次数依据训练记录，未再次执行每次梯度更新。该项不产生季节评分或选停结果。

~~~bash
python -B -m validation.fusion_screen --root "$SCREEN" --data "$DATA" \
    --protocol "$PH" --seasons 12 --out "$OUT"
~~~

## 4　全量选停

仅当 48 格和长带对照的 1,320 条轨迹全部通过核验后才能选停。程序拒绝用单季、单初值或不完整的比较代替。完成后再独立复核三个留出成员。下列命令不运行任何 SODA 选型、外层评分或 GODAS 历史比较。

~~~bash
python -B -m ocean_fusion.source select --root "$SCREEN" --protocol "$PH"
~~~
