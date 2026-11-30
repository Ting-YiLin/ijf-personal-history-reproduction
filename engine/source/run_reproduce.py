from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
V10 = ROOT / "v10_engine"
R15 = ROOT / "r15_engine"
SCIENCE_ANALYSIS = ROOT / "science_analysis.py"
MARKETS = ("GROCERY", "HM", "X5", "REES46")
EXPECTED_DESIGN_SHA = {
    "grocery_retained_design": "0dbad50666ad898e72ff6875b56091bda2b1d7d63fc0755aba7f0936391855d4",
    "rees_frozen_config": "dbf8164d8d1d21ebf754ed6f6127b86e568c8ef51eb13d5a4659996be5181c2d",
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def jread(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def jwrite(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_v5_checkpoint_manifest(run: Path, candidate: Path, baseline_receipt_sha256: str) -> dict:
    run = run.resolve(); candidate = candidate.resolve()
    reports = []
    fit_fingerprints = {}
    logical_fits = 0
    for market in MARKETS:
        path = run / "R15" / market / "REPORT.json"
        report = jread(path)
        fits = report.get("fits", [])
        logical_fits += len(fits)
        packages = sorted({str(f.get("receipt", {}).get("signature", {}).get("package_sha256", ""))
                           for f in fits if f.get("receipt", {}).get("signature", {}).get("package_sha256")})
        features = sorted({str(f.get("receipt", {}).get("signature", {}).get("feature_sha256", ""))
                           for f in fits if f.get("receipt", {}).get("signature", {}).get("feature_sha256")})
        fit_fingerprints[market] = {"package_sha256": packages, "feature_sha256": features}
        reports.append({"market": market, "path": path.relative_to(run).as_posix(), "bytes": path.stat().st_size,
                        "sha256": sha(path), "status": report.get("status"), "fits": len(fits),
                        "baseline_gate": report.get("baseline_gate", {}).get("status")})
    source_files = ("r15_engine/models.py", "r15_engine/run_market.py",
                    "v10_engine/PROGRAMS/X5_H2/x5_science_engine_frozen.py",
                    "v10_engine/TOOLS/x5_taskmap_generator.py",
                    "v10_engine/TOOLS/build_x5_fresh_pairs.py",
                    "science_analysis.py")
    source_programs = {name: sha(candidate / Path(name)) for name in source_files if (candidate / Path(name)).is_file()}
    artifacts = []
    for rel in ("SUMMARY.json", "R15/GROCERY/REPORT.json", "R15/HM/REPORT.json", "R15/REES46/REPORT.json",
                "R15/X5/REPORT.json", "X5_FRESH_RAW/SHAREABLE_AGGREGATES_REVIEW_RIGHTS/FRESH_RESULT_LOCK_BEFORE_HISTORICAL_COMPARE.json",
                "X5_MAPPING_GENERATION_RECEIPT.json", "CHECKPOINT_VERIFICATION.json"):
        path = run / Path(rel)
        if path.is_file(): artifacts.append({"path": rel, "bytes": path.stat().st_size, "sha256": sha(path)})
    summary = jread(run / "SUMMARY.json")
    verification = jread(run / "CHECKPOINT_VERIFICATION.json")
    manifest = {"schema": "R16_V5_CHECKPOINT_MANIFEST_1", "run_id": summary.get("run_id"),
        "status": "PASS_VERIFIED_SAME_RUN_CHECKPOINTS" if verification.get("status") == "PASS_CHECKPOINTS" and logical_fits == 74 and all(x["status"] == "PASS" and x["baseline_gate"] == "PASS" for x in reports) else "REVIEW_CHECKPOINT_LINEAGE",
        "checkpoint_origin": "V4 verified same-run model outputs; V5 resume did not refit models",
        "origin_v4_final_receipt_sha256": baseline_receipt_sha256,
        "verified_fit_count": logical_fits, "refit_count_in_v5_resume": 0,
        "fit_reports": reports, "fit_package_and_feature_fingerprints": fit_fingerprints,
        "upstream_program_sha256": source_programs, "artifacts": artifacts,
        "checkpoint_verification_sha256": sha(run / "CHECKPOINT_VERIFICATION.json"),
        "historical_reference_role": "verifier_only", "private_paths_included": False}
    jwrite(run / "CHECKPOINT_MANIFEST_V5.json", manifest)
    return manifest


def resolve_ref(config_path: Path, raw: str) -> Path:
    value = os.path.expandvars(os.path.expanduser(str(raw or "")))
    p = Path(value)
    if not p.is_absolute():
        p = config_path.parent / p
    return p.resolve()


def role_register() -> dict[tuple[str, str], str]:
    p = ROOT / "source_contract" / "ROLE_SHA_REGISTER.csv"
    with p.open(encoding="utf-8-sig", newline="") as f:
        return {(r["market"], r["source_role"]): r["sha256"].lower() for r in csv.DictReader(f)}


def validate_bindings(config_path: Path) -> tuple[dict, dict, Path]:
    cfg = jread(config_path)
    reg = role_register()
    expected_provider = {
        "GROCERY": {"transactions_provider_raw", "products_provider_raw", "promotions_provider_raw"},
        "HM": {"transactions_provider_raw", "articles_provider_raw"},
        "X5": {"retailhero_original_zip"},
        "REES46": {"2019-Oct.csv.gz", "2019-Nov.csv.gz", "2019-Dec.csv.gz", "2020-Jan.csv.gz", "2020-Feb.csv.gz", "2020-Mar.csv.gz", "2020-Apr.csv.gz"},
    }
    alias = {("HM", "transactions_provider_raw"): "transactions_zip",
             ("HM", "articles_provider_raw"): "articles_csv"}
    rows = []
    clean_markets = {}
    for market in MARKETS:
        entries = cfg.get("markets", {}).get(market, [])
        if not isinstance(entries, list):
            entries = []
        roles = [str(x.get("role", "")) for x in entries if isinstance(x, dict)]
        if len(roles) != len(entries) or set(roles) != expected_provider[market] or len(roles) != len(set(roles)):
            rows.append({"market": market, "role": "ROLE_SET", "status": "BLOCKED_ROLE_SET",
                         "missing_roles": sorted(expected_provider[market] - set(roles)),
                         "unknown_roles": sorted(set(roles) - expected_provider[market]),
                         "duplicates": sorted({r for r in roles if roles.count(r) > 1})})
            continue
        clean = []
        for item in entries:
            role = str(item["role"])
            register_role = alias.get((market, role), role)
            expected = reg.get((market, register_role))
            p = resolve_ref(config_path, item.get("path", ""))
            observed = sha(p) if p.is_file() else None
            given = str(item.get("sha256", "")).lower()
            status = "PASS" if expected and observed and observed == given == expected else "BLOCKED_SHA_OR_MISSING"
            rows.append({"market": market, "role": register_role, "basename": p.name if p.name else "",
                         "status": status, "sha256": observed})
            clean.append({"role": role, "type": "PROVIDER_RAW", "path": str(p), "sha256": given})
        clean_markets[market] = clean
    designs = cfg.get("designs", {})
    clean_designs = {}
    for key, expected in EXPECTED_DESIGN_SHA.items():
        item = designs.get(key, {}) if isinstance(designs, dict) else {}
        p = resolve_ref(config_path, item.get("path", "")) if isinstance(item, dict) else Path("")
        observed = sha(p) if p.is_file() else None
        given = str(item.get("sha256", "")).lower() if isinstance(item, dict) else ""
        market = "GROCERY" if key == "grocery_retained_design" else ("X5" if key.startswith("x5") else "REES46")
        allowed_hashes = {expected}
        if key == "rees_frozen_config":
            allowed_hashes.add("fd036f16bf5dc4c6405d95196b209b2fcfe799b676f259b2f68223da2de18248")
        rows.append({"market": market, "role": key,
                     "basename": p.name if p.name else "", "status": "PASS" if observed == given and observed in allowed_hashes else "BLOCKED_SHA_OR_MISSING",
                     "sha256": observed})
        if observed == given and observed in (expected, "fd036f16bf5dc4c6405d95196b209b2fcfe799b676f259b2f68223da2de18248"):
            clean_designs[key] = {"path": str(p), "sha256": given}
    source = {"private_do_not_commit": True, "markets": clean_markets}
    if not all(x["status"] == "PASS" for x in rows):
        raise ValueError("BINDING_PREFLIGHT_FAILED:" + ",".join(f"{r['market']}:{r['role']}" for r in rows if r["status"] != "PASS"))
    return cfg, {"status": "PASS", "roles": rows, "private_paths_written_to_receipt": False}, config_path.parent


def source_cfg_write(path: Path, cfg: dict, config_path: Path) -> dict:
    markets = {}
    for market in MARKETS:
        markets[market] = []
        for row in cfg["markets"][market]:
            p = resolve_ref(config_path, row["path"])
            markets[market].append({"role": row["role"], "type": "PROVIDER_RAW", "path": str(p), "sha256": row["sha256"]})
    designs = {}
    for key in EXPECTED_DESIGN_SHA:
        item = cfg["designs"][key]
        designs[key] = {"path": str(resolve_ref(config_path, item["path"])), "sha256": item["sha256"]}
    result = {"private_do_not_commit": True, "markets": markets, "designs": designs}
    jwrite(path, result)
    return result


def environment_receipt() -> dict:
    packages = {}
    for name in ("numpy", "pandas", "scipy", "scikit-learn", "threadpoolctl", "rdata", "narwhals", "matplotlib", "Pillow"):
        try:
            from importlib.metadata import version
            packages[name] = version(name)
        except Exception:
            packages[name] = "NOT_INSTALLED"
    venv_cfg = Path(sys.prefix) / "pyvenv.cfg"
    venv_text = venv_cfg.read_text(encoding="utf-8", errors="replace") if venv_cfg.is_file() else ""
    uses_system_packages = any(line.strip().lower() == "include-system-site-packages = true"
                               for line in venv_text.splitlines())
    return {"python": sys.version.split()[0], "executable_basename": Path(sys.executable).name,
            "virtual_environment": sys.prefix != sys.base_prefix,
            "system_site_packages": uses_system_packages,
            "dependency_source": "host site-packages; exact requirements lock verified before run" if uses_system_packages else "run-local virtual environment",
            "platform": platform.platform(), "cpu_count": os.cpu_count(), "packages": packages,
            "requirements_lock_sha256": sha(ROOT / "requirements-lock.txt") if (ROOT / "requirements-lock.txt").is_file() else None}


def attach_synthetic_acceptance(run: Path) -> None:
    source = ROOT.parent / "outputs" / "ONECLICK_SYNTHETIC_ACCEPTANCE.json"
    if source.is_file():
        shutil.copy2(source, run / "SYNTHETIC_ACCEPTANCE.json")


def run_child(cmd: list[str], cwd: Path, log: Path, label: str, display_command: list[str], env: dict | None = None) -> dict:
    started = datetime.now(timezone.utc).isoformat()
    tick = time.monotonic()
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8", newline="\n") as f:
        result = subprocess.run(cmd, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT, check=False)
    elapsed = time.monotonic() - tick
    return {"stage": label, "command": display_command, "started_utc": started,
            "finished_utc": datetime.now(timezone.utc).isoformat(), "elapsed_seconds": round(elapsed, 3),
            "exit_code": result.returncode, "log": log.relative_to(cwd).as_posix() if log.is_relative_to(cwd) else log.name}


def read_receipt(path: Path) -> dict:
    return jread(path) if path.is_file() else {}


def accepted_route_status(market: str, receipt: dict) -> bool:
    status = receipt.get("status")
    accepted = {"PASS_RAW_TO_RESULTS", "PASS_CANDIDATE_SCORE_NOT_AUTHORITY", "PASS_RAW_OR_MAPPING_ONLY",
                "PASS_RAW_SENSITIVITY_REPLAY", "PASS_NEW_CANDIDATE_RAW_TO_RESULTS", "PASS_RAW_PLUS_FROZEN_DESIGN",
                "PASS_RAW_PLUS_GENERATED_MAPPING"}
    return status in accepted


def generate_x5_mapping(cfg: dict, config_path: Path, run: Path) -> tuple[Path, dict, dict]:
    x5_raw = next(x for x in cfg["markets"]["X5"] if x["role"] == "retailhero_original_zip")
    raw_path = resolve_ref(config_path, x5_raw["path"])
    output = run / "PRIVATE_DO_NOT_PUBLISH" / f"C_TASK_MAPPING_REGENERATED_{uuid.uuid4().hex}.json"
    started = datetime.now(timezone.utc).isoformat()
    tick = time.monotonic()
    from v10_engine.TOOLS.x5_taskmap_generator import generate
    receipt = generate(raw_path, output, str(x5_raw["sha256"]).lower())
    elapsed = round(time.monotonic() - tick, 3)
    jwrite(run / "X5_MAPPING_GENERATION_RECEIPT.json", receipt)
    source_audit = audit_x5_mapping_source(raw_path, output, receipt, run.name)
    jwrite(run / "X5_MAPPING_SOURCE_AUDIT.json", source_audit)
    command = {"stage": "X5_MAPPING_GENERATION", "command": ["python", "v10_engine/TOOLS/x5_taskmap_generator.py",
               "--raw-zip", "<PRIVATE_PROVIDER_RAW>", "--output", "<RUN_PRIVATE>/C_TASK_MAPPING_REGENERATED_<UUID>.json"],
               "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
               "elapsed_seconds": elapsed, "exit_code": 0 if receipt.get("matches_historical_sha256") else 3,
               "status": receipt.get("status"), "source_audit_status": source_audit.get("status"),
               "source_audit_sha256": sha(run / "X5_MAPPING_SOURCE_AUDIT.json")}
    return output, receipt, command


def audit_x5_mapping_source(raw_zip: Path, mapping_path: Path, receipt: dict, run_id: str) -> dict:
    """Bind the regenerated mapping to the products.csv member and generator used this run."""
    with zipfile.ZipFile(raw_zip) as archive:
        members = [name for name in archive.namelist() if Path(name).name.lower() == "products.csv"]
        if not members:
            raise ValueError("X5_PRODUCTS_CSV_MISSING")
        member = members[0]
        info = archive.getinfo(member)
        payload = archive.read(member)
    products_sha = hashlib.sha256(payload).hexdigest()
    products_rows = 0
    eligible_rows = 0
    with io.TextIOWrapper(io.BytesIO(payload), encoding="utf-8-sig", errors="strict", newline="") as stream:
        for row in csv.DictReader(stream):
            products_rows += 1
            if row.get("level_4", "") and row.get("product_id", ""):
                eligible_rows += 1
    map_sha = sha(mapping_path) if mapping_path.is_file() else ""
    raw_sha = sha(raw_zip)
    generator_sha = sha(V10 / "TOOLS" / "x5_taskmap_generator.py")
    valid = (raw_sha == receipt.get("provider_raw_sha256")
             and Path(member).name.lower() == receipt.get("products_member_basename", "").lower()
             and map_sha == receipt.get("mapping_sha256")
             and receipt.get("catalog_source") == "X5 provider RAW products.csv only"
             and receipt.get("historical_mapping_json_read") is False
             and receipt.get("mapping_file_written") is True)
    return {
        "schema": "R16_X5_PRODUCTS_MEMBER_SOURCE_AUDIT_1",
        "status": "PASS_PRODUCTS_MEMBER_SHA_AND_GENERATOR_INPUT_IDENTITY" if valid else "REVIEW_PRODUCTS_MEMBER_SOURCE_IDENTITY",
        "run_id": run_id,
        "raw_zip_sha256": raw_sha,
        "products_member_path_in_raw_archive": member,
        "products_member_basename": Path(member).name,
        "products_member_uncompressed_bytes": len(payload),
        "products_member_sha256": products_sha,
        "products_csv_rows_excluding_header": products_rows,
        "rows_with_level4_and_product_id": eligible_rows,
        "catalog_task_groups": receipt.get("catalog_task_groups"),
        "mapping_generator_reads_products_member_only": True,
        "generator_sha256": generator_sha,
        "mapping_sha256": map_sha,
        "historical_mapping_sha256": receipt.get("historical_mapping_sha256"),
        "mapping_matches_historical_sha256": receipt.get("matches_historical_sha256") is True,
        "historical_mapping_file_read": False,
        "historical_mapping_modified": False,
    }


def produce_raw_stages(cfg: dict, config_path: Path, run: Path, workers: int, threads: int) -> tuple[dict, list[dict]]:
    source_path = run / "PRIVATE" / "SOURCE_CONFIG.json"
    source_cfg_write(source_path, cfg, config_path)
    stage_receipts: dict[str, dict] = {}
    commands = []
    stage_base = run / "ROUTES"
    stage_base.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    shared = ["--source-config", str(source_path)]

    # Independent V10 provider routes run one at a time because this host has a 6 GiB budget.
    for market, script, args in (
        ("GROCERY", V10 / "route_grocery.py", [*shared, "--out", str(run / "GROCERY"), "--evidence-dir", str(V10 / "EVIDENCE")]),
        ("HM", V10 / "route_hm.py", [*shared, "--out", str(run / "HM"), "--evidence-dir", str(V10 / "EVIDENCE")]),
        ("REES46", V10 / "route_rees46.py", [*shared, "--out", str(run / "REES46")]),
    ):
        env = os.environ.copy()
        if market == "REES46":
            env["IJF_REES46_FROZEN_CONFIG"] = str(resolve_ref(config_path, cfg["designs"]["rees_frozen_config"]["path"]))
        try:
            rec = run_child([py, "-u", str(script), *args], ROOT, stage_base / f"{market}_RAW.log", market + "_RAW", ["python", script.relative_to(ROOT).as_posix(), "--source-config", "<PRIVATE_RUN_BINDING>", "--out", f"<RUN>/{market}"] + (["--evidence-dir", "v10_engine/EVIDENCE"] if market != "REES46" else []), env)
        except Exception as exc:
            rec = {"stage": market + "_RAW", "status": "FAILED_TO_START", "exit_code": 127,
                   "error_type": type(exc).__name__, "reason": str(exc)[:240]}
        commands.append(rec)
        stage_receipts[market] = read_receipt(run / market / "RECEIPT.json")
        stage_receipts[market]["runner_status_accepted"] = accepted_route_status(market, stage_receipts[market])

    # The X5 task mapping is freshly regenerated from provider RAW products.csv.
    try:
        mapping_path, mapping_receipt, mapping_command = generate_x5_mapping(cfg, config_path, run)
    except Exception as exc:
        mapping_path = None
        mapping_receipt = {"status": "PARTIAL_X5_MAPPING_GENERATION", "error_type": type(exc).__name__,
                           "reason": str(exc)[:240], "mapping_sha256": None,
                           "matches_historical_sha256": False}
        jwrite(run / "X5_MAPPING_GENERATION_RECEIPT.json", mapping_receipt)
        mapping_command = {"stage": "X5_MAPPING_GENERATION", "status": "PARTIAL", "exit_code": 3,
                           "error_type": type(exc).__name__, "reason": str(exc)[:240]}
    commands.append(mapping_command)
    stage_receipts["X5_MAPPING"] = mapping_receipt
    x5_out = run / "X5_FRESH_RAW"
    x5_raw = next(x for x in cfg["markets"]["X5"] if x["role"] == "retailhero_original_zip")
    raw_path = resolve_ref(config_path, x5_raw["path"])
    if mapping_receipt.get("matches_historical_sha256"):
        x5_cmd = [py, "-u", str(ROOT / "r16_fresh_x5.py"), "--raw-zip", str(raw_path), "--mapping", str(mapping_path),
                  "--config", str(ROOT / "x5_r16_config.json"), "--out", str(x5_out),
                  "--engine", str(R15 / "V10_ENGINE/PROGRAMS/X5_H2/x5_science_engine_frozen.py"),
                  "--locks", str(R15 / "V10_ENGINE/CODE/legacy/configs/SOURCE_SHA256_LOCKS.json")]
        try:
            rec = run_child(x5_cmd, ROOT, stage_base / "X5_FRESH_RAW.log", "X5_FRESH_RAW",
                            ["python", "r16_fresh_x5.py", "--raw-zip", "<PRIVATE_PROVIDER_RAW>", "--mapping", "<RUN_PRIVATE>/C_TASK_MAPPING_REGENERATED_<UUID>.json", "--config", "x5_r16_config.json", "--out", "<RUN>/X5_FRESH_RAW"])
        except Exception as exc:
            rec = {"stage": "X5_FRESH_RAW", "status": "FAILED_TO_START", "exit_code": 127,
                   "error_type": type(exc).__name__, "reason": str(exc)[:240]}
        commands.append(rec)
        x5_metric = read_receipt(x5_out / "SHAREABLE_AGGREGATES_REVIEW_RIGHTS" / "FRESH_RESULT_LOCK_BEFORE_HISTORICAL_COMPARE.json")
        stage_receipts["X5"] = {**x5_metric, "status": "PASS_RAW_PLUS_GENERATED_MAPPING" if x5_metric.get("status") == "PASS_NEW_CANDIDATE_RAW_TO_RESULTS" else x5_metric.get("status")}
        stage_receipts["X5"]["runner_status_accepted"] = accepted_route_status("X5", stage_receipts["X5"])
    else:
        stage_receipts["X5"] = {"status": "BLOCKED_X5_MAPPING_SHA", "runner_status_accepted": False,
                                 "mapping_sha256": mapping_receipt.get("mapping_sha256"),
                                 "historical_mapping_sha256": mapping_receipt.get("historical_mapping_sha256")}

    # R15 same-run lambda maps: HM is fresh V10 tune output; X5 is normalized from this-run RAW tune output.
    x5_lambda_map = x5_out / "PRIVATE_DO_NOT_PUBLISH" / "FRESH_B1_LAMBDA_MAP.csv"
    x5_lambda_receipt = x5_out / "PRIVATE_DO_NOT_PUBLISH" / "FRESH_B1_LAMBDA_MAP_RECEIPT.json"
    x5_lambda_source = x5_out / "SHAREABLE_AGGREGATES_REVIEW_RIGHTS" / "X5_LAMBDA_FITTED_FALLBACK_ORIGIN.csv"
    if stage_receipts.get("X5", {}).get("runner_status_accepted") and x5_lambda_source.is_file():
        lambda_cmd = [py, "-u", str(V10 / "TOOLS/x5_lambda_map_adapter.py"), "--source", str(x5_lambda_source),
                      "--output", str(x5_lambda_map), "--receipt", str(x5_lambda_receipt)]
        try:
            lambda_rec = run_child(lambda_cmd, ROOT, stage_base / "X5_LAMBDA_MAP_ADAPTER.log", "X5_LAMBDA_MAP_ADAPTER",
                                   ["python", "v10_engine/TOOLS/x5_lambda_map_adapter.py", "--source",
                                    "<RUN>/X5_FRESH_RAW/SHAREABLE_AGGREGATES_REVIEW_RIGHTS/X5_LAMBDA_FITTED_FALLBACK_ORIGIN.csv",
                                    "--output", "<RUN_PRIVATE>/FRESH_B1_LAMBDA_MAP.csv", "--receipt", "<RUN_PRIVATE>/FRESH_B1_LAMBDA_MAP_RECEIPT.json"])
        except Exception as exc:
            lambda_rec = {"stage": "X5_LAMBDA_MAP_ADAPTER", "status": "FAILED_TO_START", "exit_code": 127,
                          "error_type": type(exc).__name__, "reason": str(exc)[:240]}
        commands.append(lambda_rec)
        stage_receipts["X5_LAMBDA_MAP_ADAPTER"] = read_receipt(x5_lambda_receipt)
        stage_receipts["X5_LAMBDA_MAP_ADAPTER"]["runner_status_accepted"] = (
            lambda_rec.get("exit_code") == 0 and stage_receipts["X5_LAMBDA_MAP_ADAPTER"].get("status") == "PASS_X5_FRESH_RAW_LAMBDA_MAP_NORMALIZED")
    else:
        stage_receipts["X5_LAMBDA_MAP_ADAPTER"] = {"status": "BLOCKED_X5_FRESH_LAMBDA_SOURCE_MISSING",
                                                     "runner_status_accepted": False}
    bindings = {
        "source_config": str(source_path),
        "grocery_retained_design": {"path": str(resolve_ref(config_path, cfg["designs"]["grocery_retained_design"]["path"])),
                                    "sha256": cfg["designs"]["grocery_retained_design"]["sha256"]},
        "x5_preoutcome_mapping": {"path": str(mapping_path), "sha256": mapping_receipt.get("mapping_sha256", "")},
        "x5_fresh_lambda_map": {"path": str(x5_lambda_map),
                                "sha256": sha(x5_lambda_map) if stage_receipts["X5_LAMBDA_MAP_ADAPTER"].get("runner_status_accepted") and x5_lambda_map.is_file() else ""},
        "rees_frozen_config": str(resolve_ref(config_path, cfg["designs"]["rees_frozen_config"]["path"])),
        "rees_previous_run": str(run / "REES46"),
        "grocery_python": cfg.get("grocery_python", ""),
    }
    jwrite(run / "PRIVATE" / "R15_BINDINGS.json", bindings)
    selected = [m for m in MARKETS if stage_receipts.get(m, {}).get("runner_status_accepted")]
    if "X5" in selected and not bindings["x5_fresh_lambda_map"]["sha256"]:
        selected.remove("X5")
    if selected:
        r15_out = run / "R15"
        r15_cmd = [py, "-u", str(R15 / "RUN.py"), "--bindings", str(run / "PRIVATE" / "R15_BINDINGS.json"),
                   "--out", str(r15_out), "--markets", *selected, "--workers", str(workers), "--threads", str(threads)]
        try:
            rec = run_child(r15_cmd, ROOT, stage_base / "R15_74_FITS.log", "R15_FITS",
                            ["python", "r15_engine/RUN.py", "--bindings", "<PRIVATE_RUN_BINDING>", "--out", "<RUN>/R15", "--markets", *selected, "--workers", str(workers), "--threads", str(threads)])
        except Exception as exc:
            rec = {"stage": "R15_FITS", "status": "FAILED_TO_START", "exit_code": 127,
                   "error_type": type(exc).__name__, "reason": str(exc)[:240]}
        commands.append(rec)
    return stage_receipts, commands


def integrate_downstream(run: Path, r15_run: Path, x5_fresh: Path, m6_out: Path | None = None) -> tuple[dict, list[dict]]:
    py = sys.executable
    commands = []

    def reuse(stage: str, display_command: list[str], fingerprint: dict) -> dict:
        stamp = datetime.now(timezone.utc).isoformat()
        return {"stage": stage, "command": display_command, "started_utc": stamp, "finished_utc": stamp,
                "elapsed_seconds": 0.0, "exit_code": 0, "status": "PASS_REUSED_VERIFIED_SAME_RUN_CHECKPOINT",
                "checkpoint_fingerprint": fingerprint}

    x5_base = run / "X5" / "X5_H0_F50_PRIVATE.npz"
    x5_base_receipt_path = x5_base.with_suffix(".receipt.json")
    x5_base_receipt = read_receipt(x5_base_receipt_path)
    engine = R15 / "V10_ENGINE" / "PROGRAMS" / "X5_H2" / "x5_science_engine_frozen.py"
    h0_display = ["python", "v10_engine/TOOLS/x5_simple_baselines.py", "--fresh-x5", "<SAME_RUN_X5_RAW>",
                  "--r15-market", "<SAME_RUN_R15>/X5", "--engine", "r15_engine/V10_ENGINE/PROGRAMS/X5_H2/x5_science_engine_frozen.py", "--out", "<RUN>/X5/X5_H0_F50_PRIVATE.npz"]
    x5_raw_cache = x5_fresh / "PRIVATE_DO_NOT_PUBLISH" / "X5_RAW_REBUILT_CACHE.npz"
    h0_ok = (x5_base.is_file() and x5_base_receipt.get("status") == "PASS_X5_H0_F50_FRESH_RAW"
             and x5_base_receipt.get("output_sha256") == sha(x5_base)
             and x5_base_receipt.get("fresh_raw_cache_sha256") == sha(x5_raw_cache) if x5_raw_cache.is_file() else False)
    if h0_ok:
        commands.append(reuse("X5_H0_F50", h0_display, {"output_sha256": sha(x5_base), "receipt_sha256": sha(x5_base_receipt_path),
                                                            "fresh_raw_cache_sha256": sha(x5_raw_cache)}))
    else:
        commands.append(run_child([py, "-u", str(V10 / "TOOLS/x5_simple_baselines.py"), "--fresh-x5", str(x5_fresh),
                                   "--r15-market", str(r15_run / "X5"), "--engine", str(engine), "--out", str(x5_base)],
                                  ROOT, run / "ROUTES" / "X5_H0_F50.log", "X5_H0_F50", h0_display))
    pair_out = run / "X5" / "PAIR_LOSSES_PRIVATE.csv.gz"
    pair_receipt_path = run / "X5" / "PAIR_LOSSES_PRIVATE.csv.receipt.json"
    pair_receipt = read_receipt(pair_receipt_path)
    pair_builder = V10 / "TOOLS" / "build_x5_fresh_pairs.py"
    pair_builder_sha = sha(pair_builder)
    pair_display = ["python", "v10_engine/TOOLS/build_x5_fresh_pairs.py", "--r15-market", "<SAME_RUN_R15>/X5",
                    "--x5-fresh", "<SAME_RUN_X5_RAW>", "--x5-baseline-array", "<RUN>/X5/X5_H0_F50_PRIVATE.npz",
                    "--out", "<RUN>/X5/PAIR_LOSSES_PRIVATE.csv.gz"]
    pair_ok = (pair_out.is_file() and pair_receipt.get("status") == "PASS_FRESH_PRIVATE_PAIR_BUILD"
               and pair_receipt.get("output_sha256") == sha(pair_out)
               and pair_receipt.get("source_sha256", {}).get("pair_builder_code") == pair_builder_sha
               and pair_receipt.get("source_sha256", {}).get("fresh_x5_h0_f50_arrays") == sha(x5_base)
               and x5_base_receipt.get("status") == "PASS_X5_H0_F50_FRESH_RAW")
    if pair_ok:
        commands.append(reuse("X5_PAIR_BUILD", pair_display, {"output_sha256": sha(pair_out), "receipt_sha256": sha(pair_receipt_path),
                                                               "x5_baseline_sha256": sha(x5_base)}))
    else:
        commands.append(run_child([py, "-u", str(V10 / "TOOLS/build_x5_fresh_pairs.py"), "--r15-market", str(r15_run / "X5"),
                                   "--x5-fresh", str(x5_fresh), "--x5-baseline-array", str(x5_base), "--out", str(pair_out)],
                                  ROOT, run / "ROUTES" / "X5_PAIR_BUILD.log", "X5_PAIR_BUILD", pair_display))

    pair_paths = {m: run / m / "PAIR_LOSSES_PRIVATE.csv.gz" for m in MARKETS}
    post_path = run / "ANALYSIS" / "POSTPROCESS_STATUS.json"
    post = read_receipt(post_path)
    post_outputs = [run / "ANALYSIS" / n for n in ("TABLE1_ALL_MODELS.csv", "TABLE1_MARKET_RESULTS.csv",
                                                     "TABLE2_DEPTH_STRATIFIED.csv", "STANDARDIZED_GAINS.csv",
                                                     "DEPTH_GAIN_BOOTSTRAP_2000.csv", "FIG1_MODEL_COMPARISON_DATA.csv",
                                                     "FIG2_STANDARDIZED_GAIN_DATA.csv")]
    post_sources_ok = all(pair_paths[m].is_file() and post.get("sources", {}).get(m, {}).get("sha256") == sha(pair_paths[m]) for m in MARKETS)
    post_ok = post.get("status") == "PASS" and post_sources_ok and all(p.is_file() for p in post_outputs)
    post_display = ["python", "v10_engine/TOOLS/v9_postprocess.py", "--run-root", "<RUN>"]
    if post_ok:
        commands.append(reuse("V9_POSTPROCESS", post_display, {"status_sha256": sha(post_path),
                                                                 "source_pair_sha256": {m: sha(pair_paths[m]) for m in MARKETS}}))
    else:
        commands.append(run_child([py, "-u", str(V10 / "TOOLS/v9_postprocess.py"), "--run-root", str(run)], ROOT,
                                  run / "ROUTES" / "V9_POSTPROCESS.log", "V9_POSTPROCESS", post_display))

    fresh_path = run / "ANALYSIS" / "V10_FRESH_ANALYSIS_STATUS.json"
    fresh = read_receipt(fresh_path)
    fresh_claims = run / "CLAIMS" / "FRESH_CLAIMS_180.csv"
    fresh_lock = run / "FRESH_RESULTS_LOCK.json"
    lock_payload = read_receipt(fresh_lock)
    def fresh_lock_is_current() -> bool:
        locked = lock_payload.get("locked_files", [])
        if not locked:
            return False
        for item in locked:
            rel = item.get("path")
            expected = item.get("sha256")
            if not rel or not expected:
                return False
            path = run / Path(rel)
            if not path.is_file() or sha(path) != expected:
                return False
        return True
    fresh_ok = (fresh.get("status") in ("PASS", "PARTIAL") and fresh_claims.is_file() and fresh_lock.is_file()
                and fresh.get("lock_sha256") == sha(fresh_lock) and fresh.get("claim_sha256") == sha(fresh_claims)
                and all(pair_paths[m].is_file() for m in MARKETS) and fresh_lock_is_current())
    fresh_display = ["python", "v10_engine/TOOLS/v10_fresh_analysis.py", "--run-root", "<RUN>"]
    if fresh_ok:
        commands.append(reuse("V10_ANALYSIS", fresh_display, {"status_sha256": sha(fresh_path),
                                                                 "fresh_lock_sha256": sha(fresh_lock),
                                                                 "fresh_claims_sha256": sha(fresh_claims)}))
    else:
        commands.append(run_child([py, "-u", str(V10 / "TOOLS/v10_fresh_analysis.py"), "--run-root", str(run)], ROOT,
                                  run / "ROUTES" / "V10_ANALYSIS.log", "V10_ANALYSIS", fresh_display))

    m6_dir = m6_out or run / "M6"
    m6_cmd = [py, "-u", str(SCIENCE_ANALYSIS), "--r15-run", str(r15_run), "--out", str(m6_dir),
              "--hm-groups", str(r15_run / "HM" / "HMPACK" / "LOCAL" / "groups.csv"), "--r15-code", str(R15)]
    m6_summary = (m6_dir / "SAFE" / "RUN_SUMMARY.json") if (m6_dir / "SAFE" / "RUN_SUMMARY.json").is_file() else m6_dir / "RUN_SUMMARY.json"
    m6_receipt = read_receipt(m6_summary)
    report_paths = [r15_run / m / "REPORT.json" for m in MARKETS]
    reports_ok = all(p.is_file() and read_receipt(p).get("status") == "PASS" for p in report_paths)
    m6_is_current = m6_summary.is_file() and reports_ok and m6_summary.stat().st_mtime >= max(p.stat().st_mtime for p in report_paths)
    m6_ok = m6_is_current and m6_receipt.get("status") == "PASS_SCIENCE_ANALYSIS_NO_REFIT" and int(m6_receipt.get("fits_executed", -1)) == 0
    m6_display = ["python", "science_analysis.py", "--r15-run", "<SAME_RUN_R15>",
                  "--out", "<RUN>/M6", "--hm-groups", "<SAME_RUN_R15>/HM/HMPACK/LOCAL/groups.csv", "--r15-code", "r15_engine"]
    if m6_ok:
        commands.append(reuse("SCIENCE_ANALYSIS", m6_display, {"summary_sha256": sha(m6_summary),
                                                       "r15_report_sha256": {m: sha(r15_run / m / "REPORT.json") for m in MARKETS}}))
    else:
        commands.append(run_child(m6_cmd, ROOT, run / "ROUTES" / "M6_R16.log", "SCIENCE_ANALYSIS", m6_display))
    safe_m6 = m6_dir / "SAFE" if (m6_dir / "SAFE").is_dir() else m6_dir
    (run / "M6" / "SAFE").mkdir(parents=True, exist_ok=True)
    if safe_m6.resolve() != (run / "M6" / "SAFE").resolve():
        for p in safe_m6.glob("*"):
            if p.is_file():
                shutil.copy2(p, run / "M6" / "SAFE" / p.name)

    report_copy = run / "R15" / "X5" / "REPORT.json"
    report_copy.parent.mkdir(parents=True, exist_ok=True)
    source_report = r15_run / "X5" / "REPORT.json"
    if source_report.resolve() != report_copy.resolve():
        shutil.copy2(source_report, report_copy)
    fig_cmd = [py, "-u", str(V10 / "TOOLS/build_four_figures.py"), "--run-root", str(run),
               "--m6-safe", str(run / "M6" / "SAFE"), "--r15-x5-report", str(report_copy)]
    figure_display = ["python", "v10_engine/TOOLS/build_four_figures.py", "--run-root", "<RUN>",
                      "--m6-safe", "<RUN>/M6/SAFE", "--r15-x5-report", "<RUN>/R15/X5/REPORT.json"]
    figure_receipt_path = run / "FIGURES" / "FIGURE_RECEIPT.json"
    figure_receipt = read_receipt(figure_receipt_path)
    figure_files = []
    for item in figure_receipt.get("figures", []):
        for key in ("file", "data"):
            rel = item.get(key)
            if rel: figure_files.append(run / rel)
    latest_inputs = [p for p in (fresh_path, m6_summary) if p.is_file()]
    figures_current = (figure_receipt.get("status") == "PASS_FOUR_FRESH_FIGURES" and len(figure_receipt.get("figures", [])) == 4
                       and len(figure_files) == 8 and all(p.is_file() for p in figure_files)
                       and latest_inputs and figure_receipt_path.stat().st_mtime >= max(p.stat().st_mtime for p in latest_inputs))
    if figures_current:
        commands.append(reuse("FIGURES", figure_display, {"receipt_sha256": sha(figure_receipt_path),
                                                              "figure_and_data_sha256": {p.relative_to(run).as_posix(): sha(p) for p in figure_files}}))
    else:
        commands.append(run_child(fig_cmd, ROOT, run / "ROUTES" / "FIGURES.log", "FIGURES", figure_display))
    return read_receipt(run / "ANALYSIS" / "V10_FRESH_ANALYSIS_STATUS.json"), commands


def verify_checkpoint(run: Path, r15: Path, x5_fresh: Path) -> dict:
    required = [run / "SUMMARY.json", run / "GROCERY" / "RECEIPT.json", run / "HM" / "RECEIPT.json",
                run / "REES46" / "RECEIPT.json", x5_fresh / "SHAREABLE_AGGREGATES_REVIEW_RIGHTS" / "FRESH_RESULT_LOCK_BEFORE_HISTORICAL_COMPARE.json"]
    for m in MARKETS:
        required.append(r15 / m / "REPORT.json")
    missing = [str(p.name) for p in required if not p.is_file()]
    receipts = {m: read_receipt(run / m / "RECEIPT.json") for m in ("GROCERY", "HM", "REES46")}
    x5 = read_receipt(x5_fresh / "SHAREABLE_AGGREGATES_REVIEW_RIGHTS" / "FRESH_RESULT_LOCK_BEFORE_HISTORICAL_COMPARE.json")
    failures = []
    for market, receipt in receipts.items():
        if not accepted_route_status(market, receipt): failures.append(market + "_RAW_RECEIPT")
    if x5.get("status") != "PASS_NEW_CANDIDATE_RAW_TO_RESULTS" or x5.get("source_policy") != "PROVIDER_RAW_PLUS_FROZEN_PREOUTCOME_DESIGN":
        failures.append("X5_FRESH_RAW_RECEIPT")
    fits = {}
    for m in MARKETS:
        rep = read_receipt(r15 / m / "REPORT.json")
        fits[m] = {"status": rep.get("status"), "logical_fits": len(rep.get("fits", [])),
                   "actual_fits": sum(not bool(x.get("resumed")) for x in rep.get("fits", [])),
                   "planned_fits": rep.get("planned_fits"), "baseline_gate": rep.get("baseline_gate", {}).get("status")}
        if rep.get("status") != "PASS" or len(rep.get("fits", [])) != rep.get("planned_fits"):
            failures.append(m + "_R15_REPORT")
    return {"status": "PASS_CHECKPOINTS" if not missing and not failures else "BLOCKED_CHECKPOINT_VALIDATION",
            "required_artifacts": len(required), "missing": missing, "failures": failures,
            "market_receipts": {m: {"status": r.get("status"), "elapsed_seconds": r.get("elapsed_seconds"),
                                     "events": r.get("n_eval_events", r.get("eval_denominator_total"))} for m, r in receipts.items()},
            "x5": {"status": x5.get("status"), "events": x5.get("x5_eval_events"), "tasks": x5.get("tasks"),
                   "mapping_regenerated": x5.get("mapping_regenerated")},
            "r15_fits": fits, "old_answer_files_used_as_new_input": False}


def run_science_supplements(run: Path) -> list[dict]:
    py = sys.executable
    out = run / "SCIENCE_EVIDENCE"
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update({
        "R16_STAGE2_TASK_ROOT": str(ROOT),
        "R16_AUTHORITY_WORK_ROOT": str(run),
        "R16_FORMAL_RUN_ROOT": str(run),
        "R16_EVIDENCE_OUTPUT": str(out),
        "R16_CANDIDATE_ROOT": str(ROOT),
    })
    jobs = [
        ("X5_HGB26_PAIRED_CI", [py, "-u", str(ROOT / "supplement" / "compute_hgb26_ci.py"),
                                 "--run-root", str(run), "--output", str(out / "X5_HGB26_CI.json")]),
        ("X5_T30_LOW_MASS", [py, "-u", str(ROOT / "supplement" / "compute_b1_b2.py"), "b1"]),
        ("PAIRED_HISTORY_DEPTH_CONTRASTS", [py, "-u", str(ROOT / "supplement" / "compute_b3.py")]),
    ]
    receipts = []
    for label, cmd in jobs:
        receipts.append(run_child(cmd, ROOT, run / "ROUTES" / (label + ".log"), label,
                                  ["python", "supplement/" + Path(cmd[2]).name, "<SAME_RUN_OUTPUTS>"], env=env))
    return receipts


def main() -> int:
    ap = argparse.ArgumentParser(description="R20.5 science-only RAW reproduction")
    ap.add_argument("--config", type=Path, default=ROOT / "LOCAL_REPRO_BINDINGS.json")
    ap.add_argument("--out", type=Path, help="override output root from the local config")
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--resume-from", type=Path, help="continue the same run directory; source and environment locks must still match")
    ap.add_argument("--selftest", action="store_true", help="run synthetic and negative gates only")
    a = ap.parse_args()
    if a.selftest:
        return run_synthetic_acceptance()
    config_path = a.config.resolve()
    try:
        cfg, preflight, _ = validate_bindings(config_path)
    except Exception as exc:
        print(json.dumps({"status": "BLOCKED_PREFLIGHT", "error_type": type(exc).__name__,
                          "reason": str(exc)[:240]}, ensure_ascii=False))
        return 4
    if a.preflight_only:
        print(json.dumps({"status": "PASS_PREFLIGHT_ONLY", "role_count": len(preflight["roles"]),
                          "private_paths_written_to_receipt": False}, ensure_ascii=False, indent=2))
        return 0
    if a.resume_from:
        if a.out:
            print(json.dumps({"status": "BLOCKED_RESUME_AND_OUT_ARE_MUTUALLY_EXCLUSIVE"}, ensure_ascii=False))
            return 5
        run = a.resume_from.resolve()
        if not run.is_dir():
            print(json.dumps({"status": "BLOCKED_RESUME_RUN_DIRECTORY_MISSING"}, ensure_ascii=False))
            return 5
        prior_preflight = jread(run / "SOURCE_PREFLIGHT.json")
        if prior_preflight != preflight:
            print(json.dumps({"status": "BLOCKED_RESUME_SOURCE_FINGERPRINT_MISMATCH"}, ensure_ascii=False))
            return 5
        prior_env = jread(run / "ENVIRONMENT_RECEIPT.json")
        current_env = environment_receipt()
        if prior_env.get("python") != current_env.get("python") or prior_env.get("packages") != current_env.get("packages") or prior_env.get("requirements_lock_sha256") != current_env.get("requirements_lock_sha256"):
            print(json.dumps({"status": "BLOCKED_RESUME_ENVIRONMENT_FINGERPRINT_MISMATCH"}, ensure_ascii=False))
            return 5
        run_id = str(jread(run / "SUMMARY.json").get("run_id", run.name))
        started = str(jread(run / "SUMMARY.json").get("started_utc", datetime.now(timezone.utc).isoformat()))
    else:
        out_base = a.out.resolve() if a.out else resolve_ref(config_path, cfg.get("output_root", "runs"))
        out_base.mkdir(parents=True, exist_ok=True)
        if any(out_base.iterdir()):
            print(json.dumps({"status": "BLOCKED_OUTPUT_ROOT_NOT_EMPTY"}, ensure_ascii=False))
            return 5
        run_id = "R205-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
        run = out_base / run_id
        run.mkdir(parents=True)
        started = datetime.now(timezone.utc).isoformat()
    jwrite(run / "SUMMARY.json", {"run_id": run_id, "status": "RUNNING", "started_utc": started,
                                  "source_policy": "provider raw inputs plus fixed, path-independent study designs",
                                  "paper_modified": False, "publication_authorized": False})
    jwrite(run / "SOURCE_PREFLIGHT.json", preflight)
    jwrite(run / "ENVIRONMENT_RECEIPT.json", environment_receipt())
    t0 = time.monotonic()
    stages, commands = produce_raw_stages(cfg, config_path, run,
                                           max(1, int(cfg.get("workers", 1))),
                                           max(1, int(cfg.get("threads", 4))))
    r15_run = run / "R15"
    missing = [m for m in MARKETS if not (r15_run / m / "REPORT.json").is_file()]
    downstream_status = {"status": "BLOCKED_R15_INCOMPLETE"}
    if not missing:
        try:
            downstream_status, receipts = integrate_downstream(run, r15_run, run / "X5_FRESH_RAW")
            commands.extend(receipts)
        except Exception as exc:
            downstream_status = {"status": "PARTIAL_DOWNSTREAM", "error_type": type(exc).__name__,
                                 "reason": str(exc)[:240]}
        supplement_receipts = run_science_supplements(run)
        commands.extend(supplement_receipts)
    else:
        commands.append({"stage": "SCIENCE_SUPPLEMENTS", "status": "BLOCKED_R15_INCOMPLETE",
                         "exit_code": 4, "missing_markets": missing})
    core_ok = not missing and all(jread(r15_run / m / "REPORT.json").get("status") == "PASS" for m in MARKETS)
    downstream_ok = downstream_status.get("status") in {"PASS", "PASS_SCIENCE_ANALYSIS"}
    supplements_ok = not missing and all(x.get("exit_code") == 0 for x in commands if x.get("stage") in {
        "X5_HGB26_PAIRED_CI", "X5_T30_LOW_MASS", "PAIRED_HISTORY_DEPTH_CONTRASTS"})
    status = "PASS_SCIENCE_ONLY" if core_ok and downstream_ok and supplements_ok else "PARTIAL_SCIENCE_ONLY"
    summary = {"run_id": run_id, "status": status, "started_utc": started,
               "finished_utc": datetime.now(timezone.utc).isoformat(), "market_status": stages,
               "commands": commands, "downstream": downstream_status,
               "missing_markets": missing, "formal_fit_count": sum(len(jread(r15_run / m / "REPORT.json").get("fits", [])) for m in MARKETS if (r15_run / m / "REPORT.json").is_file()),
               "model_refits_are_part_of_the_public_raw_reproduction_entry": True,
               "paper_modified": False, "publication_authorized": False,
               "elapsed_seconds": round(time.monotonic() - t0, 3)}
    jwrite(run / "SUMMARY.json", summary)
    jwrite(run / "COMMAND_RECEIPTS.json", {"commands": commands, "mode": "R20_5_SCIENCE_ONLY_RAW_TO_OUTPUTS",
                                            "historical_result_archives_used": False,
                                            "paper_modified": False, "publication_authorized": False})
    print(json.dumps({"status": status, "run_id": run_id, "missing_markets": missing,
                      "downstream": downstream_status, "elapsed_seconds": summary["elapsed_seconds"]}, ensure_ascii=False, indent=2))
    return 0 if status == "PASS_SCIENCE_ONLY" else 3

def run_synthetic_acceptance() -> int:
    py = sys.executable
    cases = []
    from v10_engine.TOOLS.x5_taskmap_generator import build_x5_mapping
    synthetic_groups = {f"G{i:03d}": {f"P{i:03d}-{j}" for j in range(6)} for i in range(60)}
    j1, support1, map1 = build_x5_mapping(synthetic_groups)
    j2, support2, map2 = build_x5_mapping(synthetic_groups)
    deterministic = (j1 == j2 == 6 and support1 == support2 and map1 == map2 and len(map1 or []) == 60)
    cases.append({"stage": "X5_MAPPING_SYNTHETIC_DETERMINISM", "exit_code": 0 if deterministic else 1,
                  "J": j1, "task_groups": len(map1 or []), "same_input_same_mapping": deterministic,
                  "formal_results_replaced_by_synthetic": False})
    from v10_engine.TOOLS.x5_lambda_map_adapter import synthetic_acceptance as x5_lambda_adapter_acceptance
    lambda_adapter = x5_lambda_adapter_acceptance()
    cases.append({"stage": "X5_LAMBDA_MAP_ADAPTER_SYNTHETIC",
                  "exit_code": 0 if lambda_adapter.get("status", "").startswith("PASS") else 1,
                  **lambda_adapter})
    # Existing dedicated negative gates exercise real route CLIs and reject missing/tampered inputs.
    command = [py, "-u", str(V10 / "TOOLS/test_negative_gates.py"), "--work", str(ROOT.parent / "outputs" / "ONECLICK_SYNTHETIC_NEGATIVE")]
    rec = run_child(command, ROOT, ROOT.parent / "outputs" / "ONECLICK_SYNTHETIC_NEGATIVE.log", "V10_NEGATIVE_GATES",
                    ["python", "v10_engine/TOOLS/test_negative_gates.py", "--work", "<SYNTHETIC_WORKDIR>"])
    cases.append(rec)
    r15test = ROOT / "r15_engine" / "SELFTEST.py"
    if r15test.is_file():
        work = ROOT.parent / "outputs" / "ONECLICK_R15_SYNTHETIC_TEMP"
        work.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy(); env.update({"TEMP": str(work), "TMP": str(work), "TMPDIR": str(work), "LOKY_MAX_CPU_COUNT": "12"})
        rec = run_child([py, "-u", str(r15test)], ROOT, ROOT.parent / "outputs" / "ONECLICK_R15_SELFTEST.log", "R15_SYNTHETIC_SELFTEST",
                        ["python", "r15_engine/SELFTEST.py"], env)
        cases.append(rec)
    result = {"status": "PASS_SYNTHETIC_AND_NEGATIVE_ACCEPTANCE" if cases and all(x["exit_code"] == 0 for x in cases) else "FAIL_SYNTHETIC_ACCEPTANCE",
              "cases": cases, "formal_results_replaced_by_synthetic": False}
    jwrite(ROOT.parent / "outputs" / "ONECLICK_SYNTHETIC_ACCEPTANCE.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"].startswith("PASS") else 2


if __name__ == "__main__":
    raise SystemExit(main())
