"""Exercise the launcher and both generations of analysis logs."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run import launch_run
from summarize_szc_tkpr_k1_shared import records
from summarize_ts5_cpr_1m import Export
from detail_logs import archive_logs, open_log


class DetailLogs(unittest.TestCase):
    def test_success_and_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            for code in (0, 1):
                out = Path(tmp) / str(code)
                path = out / "experiment_metrics.jsonl"
                update = out / "example_updates.jsonl"
                def finish(*args, **kwargs):
                    for file in (path, update, out / "evaluations.jsonl"):
                        file.write_text('{"value": 12}\n')
                    return code
                plan = dict(request=dict(suite="test"), details=dict(protocol={}), command=[])
                with patch("run.subprocess.call", side_effect=finish):
                    self.assertEqual(launch_run(plan, {"SC2PATH": tmp}, out), code)
                self.assertEqual(path.exists(), bool(code))
                self.assertTrue((out / "evaluations.jsonl").is_file())
                self.assertEqual(list(records(path)), [{"value": 12}])
                self.assertEqual(list(Export({}, out).lines(update)), [{"value": 12}])
                with open_log(update) as stream:
                    self.assertEqual(stream.read(), '{"value": 12}\n')

    def test_archive_collision_preserves_both(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test_updates.jsonl"
            path.write_text("new")
            target = Path(str(path) + ".gz")
            target.write_bytes(b"prior")
            with self.assertLogs(level="ERROR"):
                archive_logs(Path(tmp))
            self.assertEqual(path.read_text(), "new")
            self.assertEqual(target.read_bytes(), b"prior")
