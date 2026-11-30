"""Check local provider and fixed-design bindings without exposing their paths."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENGINE = ROOT / "engine" / "source"


def main() -> int:
    binding = ROOT / "engine" / "source" / "LOCAL_REPRO_BINDINGS.json"
    if not binding.is_file():
        print(json.dumps({"status": "BLOCKED_LOCAL_BINDINGS_MISSING",
                          "instruction": "Copy LOCAL_REPRO_BINDINGS.example.json to LOCAL_REPRO_BINDINGS.json and enter authorized local paths."}))
        return 4
    command = [sys.executable, "-B", str(ENGINE / "run_reproduce.py"), "--config", str(binding), "--preflight-only"]
    result = subprocess.run(command, cwd=ENGINE, capture_output=True, text=True, check=False)
    try:
        payload = json.loads(result.stdout.strip().splitlines()[-1])
    except Exception:
        payload = {"status": "BLOCKED_PREFLIGHT", "reason": "The local preflight did not return a valid receipt."}
    safe = {key: value for key, value in payload.items() if key not in {"paths", "local_paths"}}
    safe["exit_code"] = result.returncode
    print(json.dumps(safe, ensure_ascii=False, indent=2))
    return 0 if result.returncode == 0 and payload.get("status") == "PASS_PREFLIGHT_ONLY" else 4


if __name__ == "__main__":
    raise SystemExit(main())
