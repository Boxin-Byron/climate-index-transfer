"""Exercise the atmospheric CLI's boundary with the frozen DJF training archive."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_djf_scores import _build_synthetic_workspace
from scripts import nino_auxiliary as aux


class ArchiveBoundary(unittest.TestCase):
    def test_cli_checks_the_same_records_as_the_winter_scorer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs, archive, _, _ = _build_synthetic_workspace(root)
            cmd = ["--runs-root", str(runs), "--midterm-dir", str(archive / "DJF"),
                   "--out", str(root / "aux")]
            # Keep this a preflight test: no external files are opened.
            with patch.object(aux, "run_pipeline") as pipeline:
                self.assertEqual(aux.main(cmd), 0)
                pipeline.assert_called_once()
                pipeline.reset_mock()
                record = runs / "cnn-lstm-42" / "run.json"
                original = record.read_bytes()
                record.write_text(json.dumps(dict(json.loads(original), status="failed")))
                with self.assertRaises(ValueError):
                    aux.main(cmd)
                record.write_bytes(original)
                member = next((archive / "DJF").glob("C*H*_seed*.json"))
                member.write_text(json.dumps(dict(json.loads(member.read_bytes()), lead=3)))
                with self.assertRaises(ValueError):
                    aux.main(cmd)
                pipeline.assert_not_called()


if __name__ == "__main__":
    unittest.main()
