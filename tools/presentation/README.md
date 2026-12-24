# 海温预测汇报模板

在本目录执行下列命令。需要 Python 3.10 及以上版本和 Node.js 20 及以上版本。建议先在独立的 Python 虚拟环境中安装依赖。生成过程不联网，也不读取原始海温数据。

```sh
python -m pip install -r requirements.txt
npm ci --ignore-scripts
python -B prep_speech.py
node build_deck.mjs
python -B test_template.py
```

`prep_speech.py` 生成讲稿和问答，`build_deck.mjs` 调用同一个 Python 读取程序，生成带逐页备注的可编辑演示文稿。若 Python 命令名不同，请把环境变量 `PYTHON` 设为对应的可执行程序。生成文件默认为 `build/enso-speech.docx`、`build/enso-qa.docx` 和 `build/enso.pptx`。再次生成会覆盖同名文件。

## 选取资料

两个命令接受相同选项。`--config FILE` 指定配置，`--out DIR` 指定输出目录，`--results DIR` 指定汇总结果根目录，`--methods-only` 仅展示方法。命令行相对路径以运行目录为准。默认使用仓库的 `results/`，逐项识别下述文件。缺少某项时，对应页改用文字说明。检测到残缺或错序的季节汇总时，程序会停止并提示检查。

| 结果文件 | 生成内容 |
| --- | --- |
| `Ham_scores.json` | 23 个提前期的分阶段训练与混合训练对照 |
| `lead07_ensemble/summary.csv` | 各季节相关系数、均方根误差及微调变化 |
| `lead07_ensemble/ocean_diagnostics.json` | 冬季历史指数、微调前后预报和最暖的两个冬季 |

这套读取规则只适用于上述复现实验。更换数据集或检验范围时要同步修改配置中的样本数、资料说明和问题。程序只把用于作图的系列放入随演示文稿嵌入的工作簿，发布前需确认这些数值可分享。

## 定制与隐私

复制 `example.json` 为 `report.private.json`，让两个命令使用相同的 `--config report.private.json`。通过 `basename` 修改文件名前缀，`font` 应设为展示端已有的中文字体。每页须有唯一的 `id`。保留 `cover` 为首页，`leads`、`ensemble`、`winter` 分别关联上表三项。问答通过 `slide` 关联页号。文字页使用两组 `sections`，表格页使用三列 `table`。备注与讲稿共用 `notes`。

模板没有附图。在文字页可将 `image` 替换成以下对象。图片路径相对于配置文件，只能指向其目录内的 PNG 文件。图像缺失时保留双栏文字。

```json
{"file": "private/region.png", "alt": "Niño3.4 指数覆盖的海区", "credit": "海温区域示意图，自绘"}
```

请自行核对所提供图片的授权、可见文字及元数据。生成器按原始字节嵌入图片，不清理图片信息。不要将私人配置、个人署名或带身份标识的素材加入公开版本。离线测试在临时目录中检查两种生成模式、逐页备注、讲稿、问答、图表工作簿、作者字段和异常输入。
