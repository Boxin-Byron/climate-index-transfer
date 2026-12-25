# 新增物理信息　日尺度纬向风与暖池盐度层结

## 两个可检验的假设

起点是[海气联合模型](multimodal.md)的完整配置 `joint`。这一配置已经读取海表及上层海温、气压场、站点 SOI 和卫星长波辐射场。现在追问两件事。**同一个月均风场，短时强风过程的有无和顺序是否重要？相近的海温条件下，海水的垂向盐差能否帮助判断热异常能维持多久？**

这两个来源与编码方式在检验前共同指定。扩展主模型 `both` 同时接入全部来源，再通过逐项去除或扰动解释增量。保留上一阶段的主比较。两阶段共用历史资料，不能当成两次独立验证。

### 1　逐日风可能提供月均场丢失的短时强迫信息

连续几天的异常西风可能激发赤道下沉 Kelvin 波，改变温跃层与海表温度的后续演变。西风过程也会受到海洋自身状态影响。动力学研究支持这条路径，但检验期内能否增加预报信息仍是开放问题。[事件与赤道波动](https://journals.ametsoc.org/view/journals/clim/34/15/JCLI-D-20-0723.1.xml)、[风应力扰动试验](https://journals.ametsoc.org/view/journals/clim/35/22/JCLI-D-21-0401.1.xml)、[暖池位置与风事件的关系](https://eisenman.ucsd.edu/papers/Eisenman-Yu-Tziperman-2005.pdf)。

- 使用 [NOAA PSL 的 NCEP/NCAR Reanalysis 1 日平均资料](https://www.psl.noaa.gov/thredds/catalog/Datasets/ncep.reanalysis.dailyavgs/surface_gauss/catalog.html)，取 10 米高度纬向风，单位 m/s。在 5°S–5°N、130°E–210°E 之间每 10° 经度形成一个区域，共 8 区。按格点与区域的球面交叠面积分别求日平均。它是再分析风速，不能当成直接测得的海面风应力。
- 沿用气象时间窗 o−3 至 o−1，o 为最后一个海温月。取 1983 年 4 月 1 日至 2017 年 5 月 31 日的 12,480 天。训练折按去重自然月选取真实日，分历月和经带计算均值与总体标准差，保留月内波动。每个有效三日窗口使用横跨 8 个经带的时间卷积，经非线性变换，对每个通道取均值和最大值，再投影成 4 维。变长月份尾部填充不能进入卷积汇总，三日窗不能跨月。该设计可能漏掉恰好跨月的过程。
- 月均对照把月平均风重复至真实月长，用完全相同的网络。日序对照在每个自然月内部打乱有效日，8 个经带共用同一排列，保留每日空间结构及每月边缘分布。同月在不同窗口重复出现时使用同一排列。日序扰动在训练和测试中一致，采用 NumPy RandomState，种子为 20261225 加该月距 1983 年 4 月的月数。
- 若逐日组仅优于月均组，却与打乱日序的结果接近，不能把增量解释为模型识别出了连续西风过程。这里没有按事后峰值给事件分类，也不通过未来月份确认一场风是否结束。

### 2　盐度可能描述温度场未充分表示的垂向层结

西太平洋暖池的近表层淡化可能加强密度层结，改变较冷次表层水的卷入和上层热量的保存。[Maes 等的研究](https://journals.ametsoc.org/abstract/journals/clim/18/1/jcli-3214.1.xml)讨论了盐度屏障层和暖水积累的联系。[Wang 等的预报研究](https://www.nature.com/articles/s41612-024-00763-6)给出了在另一训练设置下利用盐度的实例。两者均不能替代本试验的同期对照。

- 使用[英国气象局 EN.4.2.2 月分析 g10](https://www.metoffice.gov.uk/hadobs/en4/download-en4-2-2.html)的最终版。取暖池 5°S–5°N、150°E–180° 的 1° 网格，共 11 × 31 个中心点。两通道分别为约 5.02 米的盐度，及约 45.45 米盐度减约 5.02 米盐度。正盐差表示浅层相对较淡。该量不能直接给出混合层深度、密度层结强度或盐度屏障层厚度。
- EN4 部分质控需要接续月份的数据，最终版通常在两个月后提供。采取 o−4 至 o−2 的窗口，共 1983 年 3 月至 2017 年 4 月的 410 个月。预测 DJF 时用 2–4 月盐度、3–5 月气象资料和 4–6 月海温。[EN4 方法](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1002/2013JC009067)及[产品指南](https://www.metoffice.gov.uk/hadobs/en4/EN.4.2.2_Product_User_Guide_v1.0.pdf)。这是对发布时差的保守处理，当前再分析版本不能保证完全还原历史实时资料。
- 每折按训练期去重自然月，逐历月、通道和格点标准化。双通道局地卷积采用 3 × 3 核，输出两个通道，经 GELU 和 2 × 3 自适应平均池化后投影成 4 维。表层对照将标准化后的盐差通道设为零，保持网络结构。两层的盐度观测权重仅用于资料质量诊断，按时期汇总，不当成输入或直接观测比例。禁止引入额外温度剖面造成混淆。

## 训练与判断

新分支使用与原有来源一致的海洋查询，每一月的选择中保留一个空候选。海洋主干、历史滚动折、优化器、种子、样本数和统计方法与[原协议](multimodal.md)一致。相同来源在各对照中共享初始化规则。既有 14 个配置之外再加以下 11 个。主结果仍为第 60 步，20 和 120 步仅作敏感性检验。

| 配置 | 在 `joint` 上增加的输入或扰动 |
|---|---|
| `both` | 逐日风、近表层盐度和垂向盐差全部接入 |
| `wind_month`、`wind_daily`、`wind_shuffled` | 仅加月平均风、完整日序或打乱日序的风 |
| `salt_surface`、`salt_depth` | 仅加表层盐度，或同时加表层盐度和盐差 |
| `both_mean`、`both_surface` | 完整扩展中分别只保留月均风或不提供盐差 |
| `wind_shift`、`salt_shift`、`both_shift` | 在对应加源模型中，只将新增来源在训练折内循环平移一年。风与其有效日数一起移位，检验期不动 |

**主要对比**为 `both` 减 `joint` 的 12 季平均 RMSE。另给出 `both` 与 `ocean`、`raw` 的差值。逐日信息用 `both` 对 `both_mean` 及 `wind_daily` 对 `wind_month` 检验。盐度剖面的额外信息用 `both` 对 `both_surface` 及 `salt_depth` 对 `salt_surface` 检验。日序、移位和去分支对照只作解释。要判断两个来源是否相互补充，还需在完整模型上分别移除风或盐度。

所有指标在同一组 2000–2017 年的 18 个目标首年计算。每季先平均九个成员的预测，再算跨年指标，最后季节等权平均。12 个季节有重叠，不能把 216 个窗口当作独立年份。配对重采样按完整年份同步抽取，10,000 次，主块长三年。估计依赖样本和训练设计，不能从所试架构的升降推出某类资料普遍有效或无效。

## 资料复现

仅在服务器的项目根目录执行。已有通过校验的年度文件直接复用。首次下载逐文件串行进行，不通过代理。所需 EN4 版本为 4.2.2，下载路径的上级目录名称沿用官方[版本清单](https://www.metoffice.gov.uk/hadobs/en4/EN.4.2.2.analyses.g10.download-list.txt)。下载后按来源摘要、格网、时间轴和有效范围核对。原始年度档案、派生数组与一切逐月资料只留在服务器。

```bash
set -eu
for base in \
  https://downloads.psl.noaa.gov/Datasets/ncep.reanalysis.dailyavgs/surface_gauss \
  https://www.metoffice.gov.uk/hadobs/en4/data/en4-2-1/EN.4.2.2
do
  for year in $(seq 1983 2017)
  do
    case "$base" in
      *surface_gauss) file="uwnd.10m.gauss.$year.nc" ;;
      *) file="EN.4.2.2.analyses.g10.$year.zip" ;;
    esac
    if [ -f "data/external/$file" ]; then
      test "$(cat "data/external/$file.source")" = "$base/$file"
      (cd data/external && sha256sum -c "$file.sha256")
    else
      bash scripts/direct.sh "$base/$file" "$file"
    fi
  done
done
```

高斯风场网格按相邻格点中心的中点划分单元，再按经度交叠与纬度正弦差加权。经度格距为 1.875°，边界只覆盖部分单元。分带加权后的有效中心可能与几何中心相差约 0.02°。这是分块常数近似下的区域平均。

## 其他候选与选择依据

赤道暖水体积具有明确的海洋记忆含义。[NOAA PMEL](https://pmel.noaa.gov/elnino/upper-ocean-heat-content-and-enso/)给出的暖水体积与 T300 具有较高相关，后者已经输入海洋分支。将其列为后续海洋结构表征的对照，优先在本轮检验时间尺度显著不同的风过程和温度以外的盐度信息。MJO 的 [RMM 指数](https://journals.ametsoc.org/view/journals/mwre/132/8/1520-0493_2004_132_1917_aarmmi_2.0.co_2.xml)本身组合了 OLR 与风，存在原始信息重叠和历史基准的解释问题。本轮先保留逐日风场。
