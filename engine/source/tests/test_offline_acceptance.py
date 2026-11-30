import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from build_delivery import zip_build, sha_bytes as digest_bytes
from receipt_binding import (
    make_fresh_receipt, validate_arm_set, validate_event_identity,
    validate_fresh_receipt,
)
from stage_engine import StageEngine

TEST_TEMP_ROOT = Path(__file__).resolve().parents[1] / ".offline_test_tmp"


def temporary_directory():
    # Keep offline self-test scratch under the authorized workspace. Some locked
    # desktop profiles deny Python's default per-user TEMP path and retry forever.
    TEST_TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=TEST_TEMP_ROOT)


class OfflineAcceptance(unittest.TestCase):
    def test_fresh_binding_does_not_claim_historical_byte_identity(self):
        with temporary_directory() as td:
            root = Path(td); payload = root / "result.bin"; payload.write_bytes(b"fresh-run-bytes")
            historical = digest_bytes(b"historical-bytes")
            rec = make_fresh_receipt(
                run_id="synthetic", stage="metric", market="X5", arm="M0",
                input_hashes={"raw": "a" * 64}, code_hashes={"engine": "b" * 64},
                science_lock_sha256="c" * 64, environment_sha256="d" * 64,
                outputs={"prediction": payload}, event_count=12,
                event_fingerprint="e" * 64, candidate_count=6, nll=1.0,
                anchor_nll=1.0, historical_reference_sha256=historical,
                elapsed_seconds=0.25, fit_count=1,
            )
            self.assertNotEqual(rec["outputs"]["prediction"]["sha256"], historical)
            validate_fresh_receipt(
                rec, expected_run_id="synthetic", expected_stage="metric", expected_market="X5", expected_arm="M0",
                expected_inputs={"raw": "a" * 64}, expected_code_hashes={"engine": "b" * 64},
                expected_science_lock_sha256="c" * 64, expected_environment_sha256="d" * 64,
                expected_outputs={"prediction": payload},
                expected_events=12, expected_event_fingerprint="e" * 64, expected_candidates=6,
            )

    def test_wrong_event_identity_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "EVENT_COUNT_MISMATCH"):
            validate_event_identity(12, 11, "a" * 64, "a" * 64)
        with self.assertRaisesRegex(ValueError, "EVENT_FINGERPRINT_MISMATCH"):
            validate_event_identity(12, 12, "a" * 64, "b" * 64)

    def test_missing_arm_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "ARM_SET_MISMATCH"):
            validate_arm_set({"B1", "LOGIT", "HGB"}, {"B1", "LOGIT"})

    def test_tampered_fresh_output_fails(self):
        with temporary_directory() as td:
            root = Path(td); payload = root / "out.json"; payload.write_text("1", encoding="utf-8")
            rec = make_fresh_receipt(
                run_id="synthetic", stage="s", market="HM", arm="A",
                input_hashes={}, code_hashes={}, science_lock_sha256="a", environment_sha256="b",
                outputs={"report": payload},
            )
            payload.write_text("2", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "FRESH_OUTPUT_HASH_MISMATCH"):
                validate_fresh_receipt(
                    rec, expected_run_id="synthetic", expected_stage="s", expected_market="HM", expected_arm="A",
                    expected_inputs={}, expected_code_hashes={}, expected_science_lock_sha256="a",
                    expected_environment_sha256="b", expected_outputs={"report": payload},
                )

    def test_safe_archive_manifest(self):
        with temporary_directory() as td:
            root = Path(td); archive = root / "sample.zip"; body = b"safe-summary"
            index = f"file,bytes,sha256\nsummary.json,{len(body)},{digest_bytes(body)}\n".encode()
            with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("summary.json", body); zf.writestr("FILE_INDEX_SHA256.csv", index)
            result = zip_build(archive, [("summary.json", body), ("FILE_INDEX_SHA256.csv", index)])
            self.assertEqual(result["crc"], "PASS")
            self.assertEqual(result["members"], 2)
            with zipfile.ZipFile(archive) as zf:
                self.assertEqual(digest_bytes(zf.read("summary.json")), digest_bytes(body))

    def test_failure_isolation_and_resume(self):
        with temporary_directory() as td:
            root = Path(td); calls = {"GROCERY": 0, "X5": 0}
            jobs = [
                {"stage": "raw", "market": m, "arm": "ALL", "inputs": {"i": m}, "code": {}, "science": "s", "environment": "e"}
                for m in ("GROCERY", "X5")
            ]
            def fail(_):
                calls["GROCERY"] += 1
                raise RuntimeError("synthetic interrupted task")
            def pass_x5(_):
                calls["X5"] += 1
                return {"status": "PASS", "events": 6}
            a = StageEngine(root, resume=False).run(jobs, {"raw": lambda j: fail(j) if j["market"] == "GROCERY" else pass_x5(j)})
            self.assertEqual([x["status"] for x in a], ["FAILED", "PASS"])
            b = StageEngine(root, resume=True).run(jobs, {"raw": lambda j: fail(j) if j["market"] == "GROCERY" else pass_x5(j)})
            self.assertEqual([x["status"] for x in b], ["FAILED", "SKIPPED_MATCHING_CHECKPOINT"])
            self.assertEqual(calls, {"GROCERY": 2, "X5": 1})
            c = StageEngine(root, resume=True).run(jobs, {"raw": lambda j: {"status": "PASS"}})
            self.assertEqual([x["status"] for x in c], ["PASS", "SKIPPED_MATCHING_CHECKPOINT"])

    def test_stage_fingerprint_invalidates_changed_inputs(self):
        with temporary_directory() as td:
            root = Path(td); calls = []
            def handler(job):
                calls.append(job["inputs"]["source"])
                return {"status": "PASS"}
            def job(value):
                return {"stage": "source", "market": "HM", "arm": "ALL", "inputs": {"source": value}, "code": {}, "science": "s", "environment": "e"}
            StageEngine(root).run([job("1")], {"source": handler})
            StageEngine(root, resume=True).run([job("2")], {"source": handler})
            self.assertEqual(calls, ["1", "2"])


if __name__ == "__main__":
    unittest.main()
