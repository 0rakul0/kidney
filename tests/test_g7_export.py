"""Regression tests for compact result export; no CUDA required."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile
from src.segmentation.experiments.g7_export import export_results

class ExportTests(unittest.TestCase):
    def test_complete_and_partial(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for seed in (42,123,2026):
                run=root/f"control_s{seed}"
                run.mkdir()
                weight=b"synthetic weight"
                (run/"best_adapter.pth").write_bytes(weight)
                (run/"resume.pth").write_bytes(weight)
                (run/"protocol.json").write_text(json.dumps(dict(arm="control",seed=seed,epochs=1)))
                (run/"summary.json").write_text(json.dumps(dict(epoch=1,epochs_run=1,sha256=hashlib.sha256(weight).hexdigest())))
                for name in ("history.csv","annotations.csv","val_0.csv","val_1.csv"):
                    (run/name).write_text("example\n1\n")
            full=export_results(root,"control")
            self.assertEqual(full,root/"exports"/"G7_control_resultados.zip")
            with ZipFile(full) as z:
                self.assertEqual(len(z.namelist()),18)
                self.assertIsNone(z.testzip())
                self.assertTrue(all(n.endswith((".csv",".json")) for n in z.namelist()))
            single=export_results(root,"control",(42,))
            self.assertNotEqual(single,full)
            self.assertTrue(full.exists())
            (root/"control_s42"/"best_adapter.pth").write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                export_results(root,"control")
            self.assertTrue(full.exists())

if __name__=="__main__":
    unittest.main()
