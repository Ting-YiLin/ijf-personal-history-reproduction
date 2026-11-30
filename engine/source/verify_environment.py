from __future__ import annotations

import importlib.metadata as metadata
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIST_NAMES = {"Pillow": "Pillow", "scikit-learn": "scikit-learn"}


def main() -> int:
    if sys.version_info[:3] != (3, 13, 6):
        print(json.dumps({"status": "BLOCKED_PYTHON_VERSION", "required": "3.13.6",
                          "observed": sys.version.split()[0]}))
        return 2
    expected = {}
    for line in (ROOT / "requirements-lock.txt").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = re.fullmatch(r"([A-Za-z0-9_.-]+)==([A-Za-z0-9_.+-]+)", line)
        if not match:
            print(json.dumps({"status": "BLOCKED_INVALID_REQUIREMENT_LOCK", "line": line}))
            return 2
        expected[match.group(1)] = match.group(2)
    actual = {}
    missing = []
    mismatched = []
    for name, version in expected.items():
        try:
            actual[name] = metadata.version(DIST_NAMES.get(name, name))
        except metadata.PackageNotFoundError:
            missing.append(name)
            continue
        if actual[name] != version:
            mismatched.append({"package": name, "expected": version, "actual": actual[name]})
    status = "PASS_LOCKED_ENVIRONMENT" if not missing and not mismatched else "BLOCKED_LOCKED_ENVIRONMENT"
    print(json.dumps({"status": status, "python": sys.version.split()[0], "expected": expected,
                      "actual": actual, "missing": missing, "mismatched": mismatched}, sort_keys=True))
    return 0 if status.startswith("PASS") else 2


if __name__ == "__main__":
    raise SystemExit(main())
