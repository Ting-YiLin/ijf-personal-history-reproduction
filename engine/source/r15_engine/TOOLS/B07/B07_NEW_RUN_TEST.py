"""Synthetic guard and contrast tests for the R20.5 fresh-run B07 entrypoint."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np


UPSTREAM_PATHS = [
    "run_reproduce.py", "reproduce.py", "formal_authority.py", "build_delivery.py",
    "requirements-lock.txt", "TOLERANCE_POLICY.json", "r15_engine/RUN.py",
    "r15_engine/run_market.py", "r15_engine/features.py", "r15_engine/infra.py",
    "r15_engine/models.py", "r15_engine/stats.py", "r16_fresh_x5.py",
    "v10_engine/route_grocery.py", "v10_engine/route_hm.py",
    "v10_engine/route_rees46.py", "v10_engine/TOOLS/x5_taskmap_generator.py",
    "v10_engine/PROGRAMS/X5_H2/x5_science_engine_frozen.py",
    "v10_engine/TOOLS/build_x5_fresh_pairs.py",
    "v10_engine/TOOLS/v10_fresh_analysis.py", "v10_engine/TOOLS/v9_postprocess.py",
    "v10_engine/TOOLS/build_four_figures.py", "v5_closure.py",
]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


def build_synthetic_receipts(candidate: Path, run: Path, module) -> None:
    run_id = run.name
    h = run / "R15" / "HM"
    groups_path = h / "HMPACK" / "LOCAL" / "groups.csv"
    shard_path = h / "HMPACK" / "LOCAL" / "EVENT_SHARDS_MANIFEST.json"
    feature_path = h / "FEATURES_PRIVATE.npz"
    eval_meta_path = h / "EVAL_META_PRIVATE.npz"
    ledger_path = run / "HM" / "HM_TUNE_LAMBDA_GRID_FORMAL_FRESH.csv"
    report_path = h / "REPORT.json"
    feature_receipt_path = h / "FEATURES_RECEIPT.json"
    groups_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    groups_path.write_text("synthetic-group\n", encoding="utf-8")
    shard_path.write_text("synthetic-shard-manifest\n", encoding="utf-8")
    feature_path.write_bytes(b"synthetic-feature-payload-not-loadable")
    eval_meta_path.write_bytes(b"synthetic-evaluation-meta-payload")
    ledger_path.write_text("block_id,group_token,history_bin,fresh_selected_lambda,tune_events\n", encoding="utf-8")

    runtime, expected = module.runtime_from_lock(candidate)
    register = list(__import__("csv").DictReader(
        (candidate / "source_contract" / "SOURCE_ROLE_REGISTER.csv").open(encoding="utf-8-sig", newline="")
    ))
    raw_sha = {(r["market"], r["source_role"]): r["sha256"].lower() for r in register}
    role_map = [
        ("GROCERY", "transactions_provider_raw", "transactions_provider_raw"),
        ("GROCERY", "products_provider_raw", "products_provider_raw"),
        ("GROCERY", "promotions_provider_raw", "promotions_provider_raw"),
        ("HM", "transactions_zip", "transactions_provider_raw"),
        ("HM", "articles_csv", "articles_provider_raw"),
        ("X5", "retailhero_original_zip", "retailhero_original_zip"),
        *[("REES46", f"{month}.csv.gz", f"{month}.csv.gz") for month in (
            "2019-Oct", "2019-Nov", "2019-Dec", "2020-Jan", "2020-Feb", "2020-Mar", "2020-Apr"
        )],
    ]
    roles = []
    for market, role, register_role in role_map:
        roles.append({"market": market, "role": role, "status": "PASS",
                      "sha256": raw_sha[(market, register_role)]})
    roles.append({"market": "REES46", "role": "rees_frozen_config", "status": "PASS",
                  "sha256": "fd036f16bf5dc4c6405d95196b209b2fcfe799b676f259b2f68223da2de18248"})
    preflight = {"status": "PASS", "private_paths_written_to_receipt": False, "roles": roles}
    write_json(run / "SOURCE_PREFLIGHT.json", preflight)

    hm_raw = {r["role"]: r["sha256"] for r in roles if r["market"] == "HM"}
    crosswalk = candidate / "r15_engine" / "V10_ENGINE" / "EVIDENCE" / "HM_PRODUCT_GROUP_225_CROSSWALK.csv"
    lineage = {"groups_sha256": sha(groups_path), "roster_sha256": sha(crosswalk),
               "shard_manifest_sha256": sha(shard_path)}
    population = {"events": 292846, "clusters": 199057, "tasks": 222,
                  "depth_counts": [257890, 33120, 1808, 28], "m0_nll": 1.2503221852163646}
    input_signature = {"transactions_provider_raw": hm_raw["transactions_zip"],
                       "articles_provider_raw": hm_raw["articles_csv"], "package": "synthetic-package-lock"}
    feature_receipt = {"status": "PASS_FEATURES", "feature_sha256": sha(feature_path),
                       "input_signature": input_signature, "lineage": lineage,
                       "population": population, "runtime": runtime}
    write_json(feature_receipt_path, feature_receipt)
    metrics = {name: {"nll": 1.2} for name in (
        "B1_HIST_D28", "B1_CUMTUNE12", "B1_D28TUNE9", "B1_D28TUNE12"
    )}
    report = {"status": "PASS", "features": feature_receipt, "runtime": runtime, "metrics": metrics}
    write_json(report_path, report)

    fit_audit = {"run_id": run_id, "status": "PASS_FRESH_74_ACTUAL_FITS",
                 "expected_fit_count": 74, "actual_new_fit_count": 74,
                 "reused_fit_count": 0, "all_market_eval_events": 1610529,
                 "fresh_run_no_resume_args": True}
    write_json(run / "R15_FIT_EXECUTION_AUDIT.json", fit_audit)
    env = {"python": runtime["python"], "packages": {k: runtime[k] for k in expected},
           "requirements_lock_sha256": sha(candidate / "requirements-lock.txt")}
    write_json(run / "ENVIRONMENT_RECEIPT.json", env)
    lock_path = run / "FRESH_RESULTS_LOCK.json"
    write_json(lock_path, {"run_id": run_id, "status": "SYNTHETIC_FIXTURE_ONLY"})
    write_json(run / "SUMMARY.json", {"run_id": run_id, "status": "SYNTHETIC_FIXTURE_ONLY"})

    artifact_paths = [
        "R15/HM/FEATURES_PRIVATE.npz", "R15/HM/FEATURES_RECEIPT.json",
        "R15/HM/EVAL_META_PRIVATE.npz", "R15/HM/REPORT.json",
        "R15/HM/HMPACK/LOCAL/groups.csv", "R15/HM/HMPACK/LOCAL/EVENT_SHARDS_MANIFEST.json",
        "HM/HM_TUNE_LAMBDA_GRID_FORMAL_FRESH.csv",
    ]
    artifacts = [{"path": rel, "bytes": (run / rel).stat().st_size,
                  "sha256": sha(run / rel)} for rel in artifact_paths]
    upstream = {rel: sha(candidate / rel) for rel in UPSTREAM_PATHS}
    authority = {
        "status": "CANDIDATE_FINAL_AUTHORITY_READY_FOR_CONTROLLER_APPROVAL",
        "run_id": run_id, "fresh_results_locked_before_historical_comparison": True,
        "historical_values_used_as_calculation_inputs": False,
        "source_preflight": {"status": "PASS", "role_count": 14},
        "evaluation_events_total": 1610529, "expected_evaluation_events_total": 1610529,
        "upstream_program_sha256": upstream, "fresh_result_artifacts": artifacts,
        "markets": {"HM": {"feature_sha256": sha(feature_path),
                             "r15_report_sha256": sha(report_path),
                             "evaluation_meta_sha256": sha(eval_meta_path)}},
    }
    authority_path = run / "CANDIDATE_FINAL_AUTHORITY.json"
    write_json(authority_path, authority)
    final = {
        "run_id": run_id, "fresh_fit_execution_audit": {"sha256": sha(run / "R15_FIT_EXECUTION_AUDIT.json")},
        "candidate_final_authority": {"sha256": sha(authority_path)},
        "result_lock_sha256": sha(lock_path),
        "execution_classification": {"process_status": "PASS_FRESH_FORMAL_RUN",
            "fresh_output_root_empty_at_start": True, "resume_arguments_used": False,
            "formal_model_refits": 74, "reused_formal_model_fits": 0},
    }
    write_json(run / "FINAL_REPRO_RECEIPT.json", final)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--historical-run", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    candidate = args.candidate.resolve()
    engine = candidate / "r15_engine"
    sys.path.insert(0, str(engine))
    from stats import cluster_draws  # noqa: E402

    entrypoint = Path(__file__).with_name("B07_NEW_RUN_DIAGNOSTIC.py")
    spec = importlib.util.spec_from_file_location("b07_new_run", entrypoint)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)

    n = 48
    ix = np.arange(n)
    legacy9 = 1.0 + (ix % 4) * 0.01
    cum9 = legacy9 + ((ix % 3) - 1) * 0.00001
    cum12 = cum9 + 0.001 + (ix % 4) * 0.0001
    d289 = cum9 - 0.0002 - (ix % 4) * 0.00001
    d2812 = d289 + 0.0002 + (ix % 4) * 0.00001
    losses = {
        "legacy9": legacy9,
        "cum9": cum9,
        "cum12": cum12,
        "d289": d289,
        "d2812": d2812,
    }
    hh = ix // 3
    tasks = ix % 8
    c1, r1 = module.contrast_summary(losses, hh, tasks, __import__("stats"), reps=128)
    c2, r2 = module.contrast_summary(losses, hh, tasks, __import__("stats"), reps=128)
    expected_same_selector = float(np.mean(cum12 - cum9))
    expected_interaction = float(np.mean((d2812 - d289) - (cum12 - cum9)))
    assert np.isclose(r1["same_selector_grid"]["mean"], expected_same_selector, atol=1e-15)
    assert np.isclose(
        r1["same_selector_prior_grid_interaction"]["mean"],
        expected_interaction,
        atol=1e-15,
    )
    assert r1 == r2
    assert r1["same_selector_grid"]["hh"]["valid_draws"] == 128
    assert r1["same_selector_grid"]["task"]["valid_draws"] == 128
    block_means = [float(np.mean((cum12 - cum9)[ix % 4 == b])) for b in range(4)]
    assert all(value > 0 for value in block_means)
    assert list(c1) == list(c2)
    assert all(np.array_equal(c1[key], c2[key]) for key in c1)

    args.work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.work) as tmp:
        synthetic_run = Path(tmp) / "SYNTHETIC_B07_INTEGRATION_TEST"
        synthetic_run.mkdir()
        build_synthetic_receipts(candidate, synthetic_run, module)
        h = synthetic_run / "R15" / "HM"
        paths = {
            "hm_features_private_npz": h / "FEATURES_PRIVATE.npz",
            "hm_features_receipt": h / "FEATURES_RECEIPT.json",
            "hm_nine_point_tune_ledger": synthetic_run / "HM" / "HM_TUNE_LAMBDA_GRID_FORMAL_FRESH.csv",
            "hm_report": h / "REPORT.json",
            "hm_prepared_groups": h / "HMPACK" / "LOCAL" / "groups.csv",
            "formal_group_crosswalk": candidate / "r15_engine" / "V10_ENGINE" / "EVIDENCE" / "HM_PRODUCT_GROUP_225_CROSSWALK.csv",
            "hm_eval_meta": h / "EVAL_META_PRIVATE.npz",
            "models_py": candidate / "r15_engine" / "models.py",
            "features_py": candidate / "r15_engine" / "features.py",
            "infra": candidate / "r15_engine" / "infra.py",
            "stats": candidate / "r15_engine" / "stats.py",
        }
        hashes = {key: module.sha(path) for key, path in paths.items()}
        locks = module.read(entrypoint.with_name("B07_SOURCE_LOCKS.json"))
        receipt = module.validate_new_run_inputs(synthetic_run, candidate, paths, hashes, locks)
        assert receipt["status"] == "PASS_NEW_FORMAL_RUN_INPUTS"
        assert receipt["full_run_evaluation_events"] == 1610529

    locks = module.read(entrypoint.with_name("B07_SOURCE_LOCKS.json"))
    try:
        module.validate_new_run_inputs(args.historical_run.resolve(), candidate, {}, {}, locks)
    except RuntimeError as exc:
        assert str(exc) == "HISTORICAL_RUN_REJECTED"
        history_gate = "PASS_REJECTED_HISTORICAL_RUN"
    else:
        raise AssertionError("the old official run must not be accepted as a new run")

    result = {
        "status": "PASS_B07_SYNTHETIC_TEST",
        "synthetic_events": n,
        "synthetic_household_clusters": int(len(np.unique(hh))),
        "synthetic_tasks": int(len(np.unique(tasks))),
        "synthetic_resamples": 128,
        "fixed_seed_reproducible": True,
        "same_selector_formula": "PASS",
        "prior_grid_interaction_formula": "PASS",
        "four_block_direction": "PASS",
        "historical_run_gate": history_gate,
        "synthetic_new_run_receipt_gate": "PASS",
        "formal_model_fits": 0,
    }
    data = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(data, encoding="utf-8")
    print(data, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
