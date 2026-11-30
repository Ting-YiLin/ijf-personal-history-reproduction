from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main() -> int:
    wrapper = load_module("rees46_route_wrapper_test", ROOT / "route_rees46.py")
    route = load_module("rees46_resume_test", ROOT / "ENGINEERING_CANDIDATE" / "rees46_route.py")
    analysis = load_module("v10_analysis_test", ROOT / "TOOLS" / "v10_fresh_analysis.py")
    checks = []
    with TemporaryDirectory(prefix="v10_resume_cache_test_") as td:
        parent = Path(td) / "prior_run"
        previous = parent / "REES46"
        generated = previous / "GENERATED_THIS_RUN"
        generated.mkdir(parents=True)
        purchase = generated / "purchase_events.bin"
        mapping = generated / "mapping.json"
        purchase.write_bytes(b"provider-raw-derived-purchase-cache")
        mapping.write_bytes(b'{"fresh_mapping":true}')
        raw_hashes = {"2019-Oct.csv.gz": "a" * 64}
        engine_sha = "e" * 64
        config_sha = "c" * 64
        lineage = {
            "raw_sha256_by_role": raw_hashes,
            "engine_sha256": engine_sha,
            "config_sha256": config_sha,
            "generated_purchase_sha256": route.hash_file(purchase),
            "generated_mapping_sha256": route.hash_file(mapping),
        }
        (previous / "lineage.json").write_text(json.dumps(lineage), encoding="utf-8")
        got_purchase, got_mapping, receipt = route.resolve_resume_cache(previous, raw_hashes, engine_sha, config_sha)
        assert got_purchase == purchase and got_mapping == mapping
        assert receipt["status"] == "REUSED_HASH_VERIFIED_PROVIDER_RAW_DERIVED_CACHE"
        checks.append("valid_fresh_raw_cache_resumes")
        assert wrapper.paired_cache_dir(Path(td) / "new_output", previous) == generated
        checks.append("paired_scores_read_the_verified_resume_cache")

        mapping.write_bytes(b'{"tampered":true}')
        try:
            route.resolve_resume_cache(previous, raw_hashes, engine_sha, config_sha)
        except RuntimeError as exc:
            assert str(exc) == "REES46_RESUME_GENERATED_CACHE_HASH_MISMATCH"
        else:
            raise AssertionError("tampered mapping cache accepted")
        checks.append("tampered_resume_cache_fails_closed")

        mapping.write_bytes(b'{"fresh_mapping":true}')
        wrong_raw = {"2019-Oct.csv.gz": "f" * 64}
        try:
            route.resolve_resume_cache(previous, wrong_raw, engine_sha, config_sha)
        except RuntimeError as exc:
            assert str(exc) == "REES46_RESUME_RAW_SOURCE_IDENTITY_MISMATCH"
        else:
            raise AssertionError("different RAW identity accepted")
        checks.append("different_raw_identity_fails_closed")

        mapping.unlink()
        try:
            route.resolve_resume_cache(previous, raw_hashes, engine_sha, config_sha)
        except RuntimeError as exc:
            assert str(exc) == "REES46_RESUME_GENERATED_CACHE_MISSING"
        else:
            raise AssertionError("missing resume cache accepted")
        checks.append("missing_resume_cache_fails_closed")

        empty_csv = Path(td) / "empty.csv"
        empty_csv.write_bytes(b"")
        assert analysis.read_csv_or_empty(empty_csv).empty
        checks.append("empty_partial_table_returns_blockable_empty_frame")

    print(json.dumps({"status": "PASS", "tests": checks}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
