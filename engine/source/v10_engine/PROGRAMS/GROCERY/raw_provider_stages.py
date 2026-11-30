"""Raw-only loader stages for markets whose frozen selection rule is unresolved.

These readers validate provider formats and temporal fields. They deliberately
do not choose candidate sets, build events, tune parameters, or score outcomes.
Their receipts are stage evidence only and must never be read as model input.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import json
import os
import tempfile
import tarfile
import time
import zipfile
from pathlib import Path


class BlockedStage(RuntimeError):
    pass


def _sources(config_path: Path, market: str) -> dict[str, Path]:
    data = json.loads(Path(config_path).read_text(encoding="utf-8-sig"))
    rows = data.get("markets", {}).get(market, [])
    return {
        str(row["role"]): Path(os.path.expandvars(str(row["path"]))).expanduser()
        for row in rows
        if row.get("path")
    }


def _header(reader, required: set[str], label: str) -> list[str]:
    fields = reader.fieldnames
    if not fields:
        raise BlockedStage(f"{label}_HEADER_MISSING")
    missing = sorted(required - set(fields))
    if missing:
        raise BlockedStage(f"{label}_SCHEMA_MISMATCH:{','.join(missing)}")
    return fields


def _date(raw: str, label: str) -> dt.date:
    try:
        return dt.date.fromisoformat(raw)
    except (TypeError, ValueError) as exc:
        raise BlockedStage(f"{label}_DATE_INVALID") from exc


def _hm(config_path: Path) -> dict:
    paths = _sources(config_path, "HM")
    tx_path = paths["transactions_provider_raw"]
    article_path = paths["articles_provider_raw"]
    required_tx = {"t_dat", "customer_id", "article_id", "price", "sales_channel_id"}
    required_articles = {
        "article_id", "product_type_name", "index_group_name",
        "section_name", "garment_group_name",
    }
    with zipfile.ZipFile(tx_path) as zf:
        members = [n for n in zf.namelist() if Path(n).name == "transactions_train.csv"]
        if len(members) != 1:
            raise BlockedStage("HM_TRANSACTION_MEMBER_MISSING_OR_DUPLICATE")
        with zf.open(members[0]) as raw, __import__("io").TextIOWrapper(raw, encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            _header(reader, required_tx, "HM_TRANSACTION")
            n = 0
            first = last = None
            for row in reader:
                if not row.get("customer_id") or not row.get("article_id"):
                    raise BlockedStage("HM_TRANSACTION_ID_EMPTY")
                day = _date(row.get("t_dat", ""), "HM_TRANSACTION")
                first = day if first is None or day < first else first
                last = day if last is None or day > last else last
                n += 1
    articles = 0
    unique_articles: set[str] = set()
    with article_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        _header(reader, required_articles, "HM_ARTICLE")
        for row in reader:
            article_id = row.get("article_id", "")
            if not article_id:
                raise BlockedStage("HM_ARTICLE_ID_EMPTY")
            articles += 1
            unique_articles.add(article_id)
    if not n or not articles:
        raise BlockedStage("HM_RAW_TABLE_EMPTY")
    return {
        "market": "HM", "status": "RAW_LOADER_PASS", "stage_only": True,
        "transaction_rows": n, "transaction_date_min": first.isoformat(),
        "transaction_date_max": last.isoformat(), "article_rows": articles,
        "unique_article_ids": len(unique_articles), "events_created": False,
        "candidate_mapping_used": False,
    }


def _read_zip_csv(zf: zipfile.ZipFile, member: str, required: set[str], label: str,
                  date_column: str | None = None, id_columns: tuple[str, ...] = ()) -> dict:
    with zf.open(member) as raw, __import__("io").TextIOWrapper(raw, encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        _header(reader, required, label)
        count = 0
        first = last = None
        unique_ids: set[str] = set()
        for row in reader:
            for col in id_columns:
                if not row.get(col):
                    raise BlockedStage(f"{label}_ID_EMPTY:{col}")
            if date_column:
                day_raw = row.get(date_column, "")
                try:
                    stamp = dt.datetime.fromisoformat(day_raw.replace("Z", "+00:00"))
                except (TypeError, ValueError) as exc:
                    raise BlockedStage(f"{label}_TIMESTAMP_INVALID") from exc
                day = stamp.date()
                first = day if first is None or day < first else first
                last = day if last is None or day > last else last
            if "product_id" in row and row["product_id"]:
                unique_ids.add(row["product_id"])
            count += 1
        return {"rows": count, "unique_product_ids": len(unique_ids),
                "date_min": first.isoformat() if first else None,
                "date_max": last.isoformat() if last else None}


def _x5(config_path: Path) -> dict:
    paths = _sources(config_path, "X5")
    source = paths["retailhero_original_zip"]
    required = {
        "data/purchases.csv": {"client_id", "transaction_id", "transaction_datetime", "product_id", "product_quantity"},
        "data/products.csv": {"product_id", "level_1", "level_2", "level_3", "level_4"},
        "data/clients.csv": {"client_id"},
        "data/uplift_train.csv": {"client_id", "treatment_flg", "target"},
    }
    with zipfile.ZipFile(source) as zf:
        names = set(zf.namelist())
        if not set(required).issubset(names):
            raise BlockedStage("X5_REQUIRED_RAW_MEMBER_MISSING")
        purchases = _read_zip_csv(zf, "data/purchases.csv", required["data/purchases.csv"],
                                  "X5_PURCHASE", "transaction_datetime", ("client_id", "product_id"))
        products = _read_zip_csv(zf, "data/products.csv", required["data/products.csv"],
                                 "X5_PRODUCT", id_columns=("product_id",))
        clients = _read_zip_csv(zf, "data/clients.csv", required["data/clients.csv"],
                                "X5_CLIENT", id_columns=("client_id",))
        # Read treatment/outcome table only to verify its raw schema. It is not
        # used by candidate construction or purchase-event scoring.
        uplift = _read_zip_csv(zf, "data/uplift_train.csv", required["data/uplift_train.csv"],
                               "X5_UPLIFT", id_columns=("client_id",))
    return {
        "market": "X5", "status": "RAW_LOADER_PASS", "stage_only": True,
        "purchase_rows": purchases["rows"], "purchase_date_min": purchases["date_min"],
        "purchase_date_max": purchases["date_max"],
        "unique_purchase_product_ids": purchases["unique_product_ids"],
        "product_rows": products["rows"], "client_rows": clients["rows"],
        "uplift_rows_schema_checked_only": uplift["rows"],
        "events_created": False, "candidate_mapping_used": False,
        "treatment_or_target_used": False,
    }


def _grocery(config_path: Path) -> dict:
    paths = _sources(config_path, "GROCERY")
    try:
        program = Path(__file__).resolve().parent
        import sys
        sys.path.insert(0, str(program))
        from grocery_rdata_reader import read_objects
    except ImportError as exc:
        raise BlockedStage("GROCERY_RDS_READER_UNAVAILABLE:rdata") from exc
    tx = read_objects(paths["transactions_provider_raw"])
    tx_df = next(iter(tx.values()))
    tx_required = {"household_id", "basket_id", "product_id", "week"}
    if not tx_required.issubset(set(tx_df.columns)):
        raise BlockedStage("GROCERY_TRANSACTION_SCHEMA_MISMATCH")
    product_archive = paths["products_provider_raw"]
    with tarfile.open(product_archive, "r:gz") as tf:
        members = [m for m in tf.getmembers() if m.isfile() and m.name.endswith("completejourney/data/products.rda")]
        if len(members) != 1:
            raise BlockedStage("GROCERY_PRODUCT_RDA_MISSING_OR_DUPLICATE")
        # rdata reads a filesystem path; use an isolated generated file that
        # is removed on exit and never included in a return archive.
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            extracted = Path(td) / "products.rda"
            src = tf.extractfile(members[0])
            if src is None:
                raise BlockedStage("GROCERY_PRODUCT_RDA_UNREADABLE")
            import shutil
            with extracted.open("wb") as target:
                shutil.copyfileobj(src, target, length=8 * 1024 * 1024)
            products = read_objects(extracted)
    product_df = next(iter(products.values()))
    if "product_id" not in product_df.columns:
        raise BlockedStage("GROCERY_PRODUCT_SCHEMA_MISMATCH")
    return {
        "market": "GROCERY", "status": "RAW_LOADER_PASS", "stage_only": True,
        "transaction_rows": int(len(tx_df)), "product_rows": int(len(product_df)),
        "events_created": False, "candidate_mapping_used": False,
    }


def run_raw_stage(market: str, raw_config: Path, out: Path) -> dict:
    started = time.monotonic()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    stage_tmp = out / ".stage_tmp"
    stage_tmp.mkdir(exist_ok=True)
    tempfile.tempdir = str(stage_tmp)
    try:
        if market == "GROCERY":
            result = _grocery(raw_config)
        elif market == "HM":
            result = _hm(raw_config)
        elif market == "X5":
            result = _x5(raw_config)
        else:
            raise BlockedStage("RAW_STAGE_NOT_REQUIRED_FOR_MARKET")
    except BlockedStage as exc:
        result = {"market": market, "status": "BLOCKED_DEPENDENCY_OR_SCHEMA", "stage_only": True,
                  "reason_code": str(exc), "events_created": False, "candidate_mapping_used": False}
    except Exception as exc:
        result = {"market": market, "status": "FAILED_RAW_LOADER", "stage_only": True,
                  "reason_code": type(exc).__name__, "events_created": False, "candidate_mapping_used": False}
    result["elapsed_seconds"] = round(time.monotonic() - started, 3)
    result["source_roles"] = sorted(_sources(raw_config, market))
    (out / "RAW_LOADER_STAGE.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--market", required=True, choices=["GROCERY", "HM", "X5"])
    parser.add_argument("--raw-config", type=Path, default=Path("CONFIG/LOCAL_PROVIDER_SOURCES.json"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run_raw_stage(args.market, args.raw_config, args.out)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    raise SystemExit(0 if result["status"] == "RAW_LOADER_PASS" else 2)
