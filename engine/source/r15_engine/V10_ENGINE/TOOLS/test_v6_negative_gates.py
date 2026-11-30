from __future__ import annotations

import csv
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "PROGRAMS" / "GROCERY"))
sys.path.insert(0, str(ROOT / "PROGRAMS" / "HM"))

import route_grocery
import grocery_raw_b1_adapter
import hm_b1_adapter


def expect_raises(label, fn, token: str) -> None:
    try:
        fn()
    except Exception as exc:
        if token not in str(exc):
            raise SystemExit(f"FAIL_{label}_WRONG_ERROR:{type(exc).__name__}:{exc}") from exc
        return
    raise SystemExit(f"FAIL_{label}_DID_NOT_FAIL_CLOSED")


def main() -> None:
    evidence = ROOT / "EVIDENCE"
    config_path = ROOT / "CONFIG" / "LOCAL_PROVIDER_SOURCES.json"
    if not config_path.is_file():
        config_path = ROOT / "CONFIG" / "LOCAL_PROVIDER_SOURCES.example.json"
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    passed = []
    with tempfile.TemporaryDirectory(prefix="ijf_v6_negative_") as temp_name:
        temp = Path(temp_name)

        bad_config = json.loads(json.dumps(config))
        bad_config["markets"]["GROCERY"][0]["sha256"] = "0" * 64
        for index, source in enumerate(bad_config["markets"]["GROCERY"]):
            hash_fixture = temp / f"hash_mismatch_fixture_{index}.rds"
            hash_fixture.write_bytes(b"test-only-not-provider-data")
            source["path"] = str(hash_fixture)
        bad_config_path = temp / "bad_source_hash.json"
        bad_config_path.write_text(json.dumps(bad_config), encoding="utf-8")
        bad_source_receipt = route_grocery.run(bad_config_path, temp / "bad_source_out", evidence)
        if bad_source_receipt.get("status") != "FAILED_SOURCE_HASH_MISMATCH":
            raise SystemExit("FAIL_SOURCE_HASH_NOT_REJECTED")
        passed.append("tampered_provider_source_hash_fail_closed")

        missing_config = json.loads(json.dumps(config))
        missing_config["markets"]["GROCERY"][0]["path"] = str(temp / "missing_provider_source.rds")
        missing_config_path = temp / "missing_source.json"
        missing_config_path.write_text(json.dumps(missing_config), encoding="utf-8")
        missing_receipt = route_grocery.run(missing_config_path, temp / "missing_source_out", evidence)
        if missing_receipt.get("status") != "BLOCKED_SOURCE":
            raise SystemExit("FAIL_MISSING_PROVIDER_SOURCE_NOT_BLOCKED")
        passed.append("missing_provider_source_blocks")

        design_src = evidence / "GROCERY_99_FROZEN_CANDIDATE_REFERENCE.csv"
        design_bad = temp / "candidate_tampered.csv"
        text = design_src.read_text(encoding="utf-8-sig")
        lines = text.splitlines()
        cells = lines[1].split(",")
        cells[1] = cells[1] + "X"
        lines[1] = ",".join(cells)
        design_bad.write_text("\n".join(lines) + "\n", encoding="utf-8")
        expect_raises("GROCERY_CANDIDATE_SET", lambda: grocery_raw_b1_adapter.build_events(
            temp / "not_read.rds", design_bad), "GROCERY_RETAINED_DESIGN_SHA256_MISMATCH_OR_MISSING")
        passed.append("tampered_candidate_set_fail_closed")

        hm_pack = temp / "hm_pack"
        (hm_pack / "CFG").mkdir(parents=True)
        (hm_pack / "CFG" / "frozen_hm.json").write_text(json.dumps({"diagnostic_only": True}), encoding="utf-8")
        hm_evidence = temp / "hm_evidence"
        hm_evidence.mkdir()
        shutil.copyfile(evidence / "HM_PRODUCT_GROUP_225_CROSSWALK.csv", hm_evidence / "HM_PRODUCT_GROUP_225_CROSSWALK.csv")
        lambda_src = evidence / "HM_LAMBDA_CROSSWALK_2700_REFERENCE.csv"
        lambda_bad = hm_evidence / "HM_LAMBDA_CROSSWALK_2700_REFERENCE.csv"
        rows = list(csv.reader(lambda_src.open("r", encoding="utf-8-sig", newline="")))
        rows[1][4] = str(float(rows[1][4]) + 0.5)
        with lambda_bad.open("w", encoding="utf-8-sig", newline="") as stream:
            csv.writer(stream).writerows(rows)
        expect_raises("HM_LAMBDA_REFERENCE", lambda: hm_b1_adapter.run(
            hm_pack, hm_evidence, temp / "hm_out"), "HM_LAMBDA_REFERENCE_SHA256_MISMATCH_OR_MISSING")
        passed.append("tampered_lambda_crosswalk_fail_closed")

    print(json.dumps({"status": "PASS", "tests": passed}, sort_keys=True))


if __name__ == "__main__":
    main()
