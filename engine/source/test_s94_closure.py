import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

from s94_closure_lock import AGGREGATE, LOCK, STATUS, write_grid12_lock, digest
from v4_acceptance import v5_closure_cell


class ClosureGateTest(unittest.TestCase):
    def test_actual_reader_and_selector_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td) / "R205-synthetic"
            artifact = run / AGGREGATE
            artifact.parent.mkdir(parents=True)
            (run / "SUMMARY.json").write_text(json.dumps({"run_id": run.name}))
            cell = "SUPPLEMENT:Table S9.4:P1:R1:C4"
            artifact.write_text("cell_id,market,metric,status,fresh_value\n" +
                                cell + ",GROCERY,grid12_nll,PASS,1.25\n")
            def read_cell():
                return v5_closure_cell(run, artifact.name, cell)
            self.assertIsNone(read_cell())
            prior = "V5_CLOSURE/SAFE/other.csv"
            (run / prior).write_text("previous aggregate\n")
            record = {"path": prior, "bytes": (run / prior).stat().st_size, "sha256": digest(run / prior)}
            (run / LOCK).write_text(json.dumps({"status": STATUS, "run_id": run.name,
                "sources": {"existing": "identity"}, "locked_files": [record],
                "reference_comparison_performed": False}))
            lock = write_grid12_lock(run, {"grid12": "synthetic"})
            self.assertIn(record, lock["locked_files"])
            self.assertEqual(lock["sources"]["existing"], "identity")
            entry = read_cell()
            self.assertEqual(entry["fresh_value"], 1.25)
            self.assertEqual(entry["source_sha256"], digest(artifact))
            self.assertEqual(entry["selector"], f"V5|GROCERY|grid12_nll|{cell}")
            lock["run_id"] = "R205-unrelated"
            (run / LOCK).write_text(json.dumps(lock))
            self.assertIsNone(read_cell())
            lock["run_id"] = run.name
            (run / LOCK).write_text(json.dumps(lock))
            artifact.write_text(artifact.read_text().replace("1.25", "1.26"))
            self.assertIsNone(read_cell())
            with self.assertRaisesRegex(ValueError, "EXISTING_GRID12_LOCK_CONFLICT"):
                write_grid12_lock(run, {"grid12": "synthetic"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
