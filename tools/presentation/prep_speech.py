"""Build a talk script and Q&A, or pass the same checked content to the slides."""
import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
SEASONS = "JFM FMA MAM AMJ MJJ JJA JAS ASO SON OND NDJ DJF".split()


def numbers(values, n, bound=1):
    if len(values) != n:
        raise ValueError(f"Expected {n} values, got {len(values)}")
    data = [float(x) for x in values]
    if not all(math.isfinite(x) and abs(x) <= bound for x in data):
        raise ValueError("Invalid or non-finite measurement")
    return data


def attach_results(slide, results):
    """Only known scientific fields enter the document. Never embed file paths."""
    key = slide["id"]
    ensemble = results / "lead07_ensemble"
    if key == "leads" and (results / "Ham_scores.json").is_file():
        data = json.loads((results / "Ham_scores.json").read_text(encoding="utf-8-sig"))
        staged, mixed = (numbers(data[k], 23) for k in ("mean", "mixed"))
        slide["series"] = {"分阶段训练": staged, "混合训练": mixed}
        slide["axes"] = ["提前月数", "平均相关系数"]
        slide["labels"] = list(map(str, range(1, 24)))
        slide["comparison"] = [["提前期", "分阶段", "混合"]] + [
            [f"{k} 个月", f"{staged[k-1]:.3f}", f"{mixed[k-1]:.3f}"] for k in (7, 12, 17)
        ]
        delta = staged[6] - mixed[6]
        fact = f"提前七个月时，两种方法的平均相关系数之差为 {delta:+.3f}（分阶段减混合）。"
        slide["evidence"] = "公开预测复算与 Ham 等的混合训练对照"
    elif key == "ensemble" and (ensemble / "summary.csv").is_file():
        with (ensemble / "summary.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        if [r["season"] for r in rows] not in (SEASONS, SEASONS + ["season_mean"]):
            raise ValueError("Expected 12 ordered seasons JFM through DJF and optional season_mean")
        groups = {"微调前": "pre", "微调后": "post", "公开结果": "author"}
        series, stats = {}, {}
        for prefix in groups.values():
            for suffix in ("r", "rmse"):
                k = f"{prefix}_{suffix}"
                seq = numbers([r[k] for r in rows[:12]], 12, 1 if suffix == "r" else 100)
                if suffix == "rmse" and min(seq) < 0:
                    raise ValueError("Negative RMSE")
                series[k], stats[k] = seq, mean(seq)
                if len(rows) == 13 and not math.isclose(float(rows[-1][k]), stats[k], abs_tol=1e-6):
                    raise ValueError(f"Inconsistent season mean for {k}")
        slide["series"] = {name: series[f"{prefix}_r"] for name, prefix in groups.items()}
        slide["axes"] = ["目标季节", "相关系数"]
        slide["labels"] = SEASONS
        slide["comparison"] = [["阶段", "相关", "RMSE (℃)"]] + [
            [name, f"{stats[prefix + '_r']:.3f}", f"{stats[prefix + '_rmse']:.3f}"]
            for name, prefix in groups.items()
        ]
        improved = sum(a < b for a, b in zip(series["post_rmse"], series["pre_rmse"]))
        dr = stats["post_r"] - stats["pre_r"]
        de = stats["post_rmse"] - stats["pre_rmse"]
        fact = (f"微调后，平均相关系数变化为 {dr:+.4f}，平均均方根误差变化为 {de:+.4f} ℃。"
                f"十二个时段中有 {improved} 个的均方根误差减小。")
        slide["evidence"] = "七个月提前期的集合预报与公开结果"
    elif key == "winter" and (ensemble / "ocean_diagnostics.json").is_file():
        data = json.loads((ensemble / "ocean_diagnostics.json").read_text(encoding="utf-8-sig"))
        n = len(data["truth"])
        if n < 2:
            raise ValueError("At least two winters required")
        truth, pre, post = (numbers(data[k], n, 100) for k in ("truth", "CMIP5", "SODA"))
        slide["series"] = {"历史指数": truth, "微调前": pre, "微调后": post}
        slide["axes"] = ["按时间排列的冬季序号", "Niño3.4 (℃)"]
        slide["labels"] = list(map(str, range(1, n + 1)))
        strongest = sorted(range(n), key=truth.__getitem__, reverse=True)[:2]
        slide["comparison"] = [["序号", "历史 (℃)", "微调后 (℃)"]] + [
            [str(i + 1), f"{truth[i]:.2f}", f"{post[i]:.2f}"] for i in strongest
        ]
        def rmse(values):
            return math.sqrt(mean((x - y) ** 2 for x, y in zip(truth, values)))
        fact = (f"表中列出历史指数最高的两个冬季。全部 {n} 个冬季的均方根误差"
                f"在微调前为 {rmse(pre):.3f} ℃，微调后为 {rmse(post):.3f} ℃。")
        slide["evidence"] = "冬季 Niño3.4 历史指数与集合预报"
    else:
        return
    slide["fact"] = fact
    slide["notes"] = fact + slide["notes"]


def prepare(config_path, results):
    cfg = json.loads(config_path.read_text(encoding="utf-8-sig"))
    if not re.fullmatch(r"[A-Za-z0-9_-]+", cfg["basename"]):
        raise ValueError("Use only letters, digits, underscores and hyphens in basename")
    ids = [s["id"] for s in cfg["slides"]]
    if not ids or ids[0] != "cover" or len(set(ids)) != len(ids):
        raise ValueError("Start with cover and give each slide a unique id")
    for slide in cfg["slides"]:
        slide["sources"] = [cfg["sources"][ref] for ref in slide.get("refs", [])]
        if results is not None:
            attach_results(slide, results)
        image = slide.get("image")
        if image:
            root = config_path.resolve().parent
            file = (root / image["file"]).resolve()
            if root not in file.parents or file.suffix.lower() != ".png":
                raise ValueError("Use a relative PNG path under the configuration directory")
            if not file.is_file():
                slide["image"] = None
            else:
                slide["image"]["file"] = str(file)
                slide["sources"].append(image["credit"])
    for q in cfg["questions"]:
        q["number"] = ids.index(q["slide"]) + 1
    return cfg


def write_documents(cfg, out):
    from docx import Document
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Mm, Pt, RGBColor

    title = cfg["slides"][0]["title"]
    out.mkdir(exist_ok=True, parents=True)
    for key, kind in (("speech", "汇报讲稿"), ("qa", "研究问答")):
        doc = Document()
        props = doc.core_properties
        props.author = props.last_modified_by = props.comments = ""
        props.title, props.subject = title, kind
        section = doc.sections[0]
        section.page_width, section.page_height = Mm(210), Mm(297)
        section.left_margin = section.right_margin = Mm(22)
        section.top_margin = section.bottom_margin = Mm(20)
        section.header_distance = section.footer_distance = Mm(9)
        for name, size, color in [("Normal", 12, "182635"), ("Title", 19, "182635"),
                                  ("Heading 1", 13, "8D1826"), ("Header", 10, "40556A"),
                                  ("Footer", 10, "40556A")]:
            style = doc.styles[name]
            style.font.name, style.font.size = cfg["font"], Pt(size)
            style.font.color.rgb = RGBColor.from_string(color)
            fonts = style.element.get_or_add_rPr().rFonts
            for attr in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme"):
                fonts.attrib.pop(qn("w:" + attr), None)
            fonts.set(qn("w:eastAsia"), cfg["font"])
        doc.styles["Normal"].paragraph_format.line_spacing = 1.15
        doc.styles["Normal"].paragraph_format.space_after = Pt(4)
        heading = doc.styles["Heading 1"].paragraph_format
        heading.space_before, heading.space_after = Pt(8), Pt(3)
        heading.keep_with_next = True
        section.header.paragraphs[0].text = kind
        footer = section.footer.paragraphs[0]
        footer.alignment = 2
        field = OxmlElement("w:fldSimple")
        field.set(qn("w:instr"), "PAGE")
        footer._p.append(field)
        doc.add_heading(title, level=0)
        entries = cfg["slides"] if key == "speech" else cfg["questions"]
        for i, row in enumerate(entries, 1):
            label, body = ((f"{i:02d}  {row['title']}", row["notes"]) if key == "speech"
                           else (f"{row['q']}（第 {row['number']} 页）", row["a"]))
            doc.add_heading(label, level=1)
            doc.add_paragraph(body).paragraph_format.keep_together = True
        target = out / f"{cfg['basename']}-{key}.docx"
        doc.save(target)
        print(target.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "example.json")
    parser.add_argument("--out", type=Path, default=HERE / "build")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--results", type=Path, default=HERE.parents[1] / "results")
    mode.add_argument("--methods-only", action="store_true", help="Ignore all results")
    parser.add_argument("--context", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    contents = prepare(args.config, None if args.methods_only else args.results)
    if args.context:
        sys.stdout.buffer.write(json.dumps(contents, allow_nan=False).encode("utf-8"))
    else:
        write_documents(contents, args.out)
