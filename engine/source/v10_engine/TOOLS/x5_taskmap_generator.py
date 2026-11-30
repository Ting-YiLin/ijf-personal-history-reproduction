from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path


"""X5 mapping logic extracted from PROGRAM/structure_gate.py.

This retains the original stable_key, products.csv catalog, J fallback, group and
alternative ordering, mapping body, and compact JSON serialization rules.
"""


SEED = "MRSP_IJF_CZ_TASKMAP_R1_20261001"
DATASET_LABEL = "C_X5"
CANDIDATE_J = (6, 4, 3)
MINIMUM_ELIGIBLE_GROUPS = 50
MAX_TASK_GROUPS = 200
EXPECTED_HISTORICAL_MAPPING_SHA256 = "08cf92b1c45c56a113cb458032f3caf1ecd82919d5d12f0fa945c5532800e5cb"
ORIGINAL_STRUCTURE_GATE_SHA256 = "3f292d6749d5c55d95466c5ef3cf079221dba2f46ae7802cb48b962b2aac04da"
SOURCE_RECOVERY_RECEIPT = "IJF_X5_MAPPING_SOURCE_RECOVERY_R1"


def stable_key(seed: str, *parts: object) -> str:
    payload = "|".join([seed, *map(str, parts)]).encode()
    return hashlib.sha256(payload).hexdigest()


def catalog_from_products_zip(raw_zip: Path) -> tuple[dict[str, set[str]], str]:
    groups: dict[str, set[str]] = {}
    with zipfile.ZipFile(raw_zip) as archive:
        members = [name for name in archive.namelist() if Path(name).name.lower() == "products.csv"]
        if not members:
            raise ValueError("X5_PRODUCTS_CSV_MISSING")
        member = members[0]
        with archive.open(member) as raw:
            text = io.TextIOWrapper(raw, encoding="utf-8-sig", errors="strict", newline="")
            for row in csv.DictReader(text):
                group = row.get("level_4", "")
                product = row.get("product_id", "")
                if group and product:
                    groups.setdefault(group, set()).add(product)
    return groups, Path(member).name


def build_x5_mapping(groups: dict[str, set[str]]) -> tuple[int | None, dict[str, int], list[dict] | None]:
    support = {str(j): sum(1 for values in groups.values() if len(values) >= j) for j in CANDIDATE_J}
    chosen = next((j for j in CANDIDATE_J if support[str(j)] >= MINIMUM_ELIGIBLE_GROUPS), None)
    if chosen is None:
        return None, support, None
    eligible = [group for group, values in groups.items() if len(values) >= chosen]
    eligible.sort(key=lambda group: stable_key(SEED, DATASET_LABEL, "GROUP", group))
    selected = eligible[:MAX_TASK_GROUPS]
    mapping = []
    for group in selected:
        alternatives = sorted(groups[group], key=lambda product: stable_key(SEED, DATASET_LABEL, "ALT", group, product))[:chosen]
        mapping.append({"task_group": group, "alternatives": alternatives})
    return chosen, support, mapping


def generate(raw_zip: Path, output: Path, provider_raw_sha256: str | None = None) -> dict:
    groups, member = catalog_from_products_zip(raw_zip)
    chosen, support, mapping = build_x5_mapping(groups)
    if mapping is None or chosen is None:
        return {"status": "BLOCKED_X5_MAPPING_INELIGIBLE", "catalog_task_groups": len(groups), "support_ge_J": support,
                "mapping_file_written": False, "historical_mapping_json_read": False}

    body = {"slot": "C", "dataset": "X5", "J": chosen,
            "construction": "frozen_hash_catalog_rule", "mapping": mapping}
    payload = json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    generated_sha256 = hashlib.sha256(payload).hexdigest()
    # Each output is a fresh private artifact; never overwrite or mutate a historical mapping.
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError("REFUSE_TO_OVERWRITE_MAPPING:" + output.name)
    output.write_bytes(payload)
    match = generated_sha256 == EXPECTED_HISTORICAL_MAPPING_SHA256
    return {
        "status": "PASS_REGENERATED_MATCHES_HISTORICAL_SHA256" if match else "MAPPING_SHA256_MISMATCH",
        "catalog_source": "X5 provider RAW products.csv only",
        "products_member_basename": member,
        "catalog_task_groups": len(groups),
        "support_ge_J": support,
        "J": chosen,
        "task_groups": len(mapping),
        "mapping_sha256": generated_sha256,
        "historical_mapping_sha256": EXPECTED_HISTORICAL_MAPPING_SHA256,
        "matches_historical_sha256": match,
        "provider_raw_sha256": provider_raw_sha256,
        "original_structure_gate_sha256": ORIGINAL_STRUCTURE_GATE_SHA256,
        "source_recovery_receipt": SOURCE_RECOVERY_RECEIPT,
        "mapping_file_written": True,
        "mapping_file_relname": output.name,
        "mapping_file_private": True,
        "historical_mapping_json_read": False,
        "historical_mapping_modified": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Rebuild the frozen X5 task mapping from provider RAW products.csv")
    parser.add_argument("--raw-zip", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--provider-raw-sha256")
    args = parser.parse_args()
    receipt = generate(args.raw_zip, args.output, args.provider_raw_sha256)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))
    return 0 if receipt.get("matches_historical_sha256") else 3


if __name__ == "__main__":
    raise SystemExit(main())
