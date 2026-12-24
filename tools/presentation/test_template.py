"""Offline smoke tests. All generated files stay in a temporary directory."""
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from prep_speech import HERE, prepare


class TemplateTests(unittest.TestCase):
    def check_package(self, file):
        with ZipFile(file) as z:
            self.assertIsNone(z.testzip())
            for name in z.namelist():
                if name.endswith(".xlsx"):
                    self.check_package(io.BytesIO(z.read(name)))
                elif name.endswith((".xml", ".rels")):
                    raw = z.read(name)
                    ET.fromstring(raw)
                    self.assertNotRegex(raw, rb"(?i)(file:/|[a-z]:[\\/]+users[\\/]|/home/|/users/)")
                    if name == "docProps/core.xml":
                        for elem in ET.fromstring(raw):
                            if elem.tag.endswith(("}creator", "}lastModifiedBy")):
                                self.assertIn(elem.text, (None, "", "PptxGenJS"))

    def test_build(self):
        for mode in (["--methods-only"], []):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                cfg = json.loads((HERE / "example.json").read_text(encoding="utf-8"))
                cfg["slides"][1]["image"] = {"file": "unavailable.png", "alt": "示例", "credit": "示例"}
                custom = root / "report.json"
                custom.write_text(json.dumps(cfg), encoding="utf-8")
                options = ["--config", str(custom), "--out", directory, *mode]
                env = dict(os.environ, PYTHON=sys.executable, PYTHONDONTWRITEBYTECODE="1")
                for command in ([sys.executable, "-B", str(HERE / "prep_speech.py")],
                                ["node", str(HERE / "build_deck.mjs")]):
                    subprocess.run(command + options, cwd=root, env=env, check=True)
                content = prepare(custom, None if mode else HERE.parents[1] / "results")
                base = cfg["basename"]
                for suffix in (".pptx", "-speech.docx", "-qa.docx"):
                    self.check_package(root / (base + suffix))
                with ZipFile(root / (base + ".pptx")) as z:
                    count = sum(bool(re.fullmatch(r"ppt/slides/slide\d+.xml", n)) for n in z.namelist())
                    self.assertEqual(count, len(cfg["slides"]))
                    charts = sum(bool(re.fullmatch(r"ppt/charts/chart\d+.xml", n)) for n in z.namelist())
                    expected = sum("series" in s for s in content["slides"])
                    self.assertEqual(charts, expected)
                    self.assertEqual(sum(n.endswith(".xlsx") for n in z.namelist()), expected)
                    self.assertFalse(any(n.startswith("ppt/media/") and not n.endswith("/") for n in z.namelist()))
                    for i, spec in enumerate(content["slides"], 1):
                        notes = ET.fromstring(z.read(f"ppt/notesSlides/notesSlide{i}.xml"))
                        self.assertIn(spec["notes"], "".join(notes.itertext()))
                with ZipFile(root / (base + "-speech.docx")) as z:
                    txt = "".join(ET.fromstring(z.read("word/document.xml")).itertext())
                    for spec in content["slides"]:
                        self.assertIn(spec["notes"], txt)
                with ZipFile(root / (base + "-qa.docx")) as z:
                    txt = "".join(ET.fromstring(z.read("word/document.xml")).itertext())
                    for question in cfg["questions"]:
                        self.assertIn(question["a"], txt)

    def test_rejects_bad_season_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dest = root / "lead07_ensemble"
            dest.mkdir()
            (dest / "summary.csv").write_text("season\nDJF\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "JFM"):
                prepare(HERE / "example.json", root)


if __name__ == "__main__":
    unittest.main()
