from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from market_dispatch import build_command, dispatch_markets

TEST_TEMP_ROOT = Path(__file__).resolve().parents[1] / ".dispatch_test_tmp"


def temporary_directory():
    TEST_TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=TEST_TEMP_ROOT)


class MarketDispatchSyntheticAcceptance(unittest.TestCase):
    def setUp(self):
        self.tmp = temporary_directory()
        self.root = Path(self.tmp.name) / "routes"
        self.root.mkdir()
        for name in ("route_grocery.py", "route_hm.py", "route_x5_combined.py", "route_rees46.py"):
            (self.root / name).write_text("# synthetic route placeholder\n", encoding="utf-8")
        self.source = Path(self.tmp.name) / "sources.json"
        self.source.write_text('{"markets": {}}', encoding="utf-8")
        self.execution = Path(self.tmp.name) / "execution.json"
        self.execution.write_text('{}', encoding="utf-8")
        self.out = Path(self.tmp.name) / "out"

    def tearDown(self):
        self.tmp.cleanup()

    def test_routes_bind_real_cli_contract_and_market_output_slots(self):
        for market, route_name in (("GROCERY", "route_grocery.py"), ("HM", "route_hm.py"),
                                   ("X5", "route_x5_combined.py"), ("REES46", "route_rees46.py")):
            command = build_command(self.root, market, self.source, self.execution, self.out / market,
                                    "python-synthetic")
            self.assertEqual(command[0:3], ["python-synthetic", "-u", str(self.root / route_name)])
            self.assertIn("--source-config", command)
            self.assertEqual(command[command.index("--source-config") + 1], str(self.source))
            self.assertEqual(command[command.index("--out") + 1], str((self.out / market).resolve()))
            self.assertEqual("--execution-config" in command, market == "X5")

    def test_synthetic_dispatch_continues_after_one_market_failure(self):
        seen = []

        def fake_run(command, cwd, check, timeout, env):
            seen.append(command)
            market = Path(command[2]).stem.removeprefix("route_").upper()
            output = Path(command[command.index("--out") + 1])
            status, code = ("BLOCKED_SYNTHETIC_FIXTURE", 4) if market == "HM" else ("PASS_SYNTHETIC_FIXTURE", 0)
            (output / "RECEIPT.json").write_text(json.dumps({"status": status}), encoding="utf-8")
            return SimpleNamespace(returncode=code)

        report = dispatch_markets(self.root, self.source, self.execution, self.out,
                                  ["GROCERY", "HM", "X5", "REES46"],
                                  {m: "python-synthetic" for m in ("GROCERY", "HM", "X5", "REES46")},
                                  process_runner=fake_run, synthetic_test=True)
        self.assertEqual(len(seen), 4)
        self.assertEqual([x["status"] for x in report["results"]], [
            "SYNTHETIC_DISPATCH_PASS_NOT_RAW", "BLOCKED_SYNTHETIC_FIXTURE",
            "SYNTHETIC_DISPATCH_PASS_NOT_RAW", "SYNTHETIC_DISPATCH_PASS_NOT_RAW"])
        self.assertEqual(len({x["output_slot"] for x in report["results"]}), 4)
        self.assertTrue(all(x["synthetic"] for x in report["results"]))
        self.assertEqual(report["fits_executed"], 0)
        self.assertEqual(report["passed_routes"], 3)

    def test_missing_x5_execution_binding_blocks_only_x5_command_build(self):
        with self.assertRaisesRegex(FileNotFoundError, "X5_EXECUTION_CONFIG_MISSING"):
            build_command(self.root, "X5", self.source, None, self.out / "X5")
        self.assertIn("route_grocery.py", build_command(self.root, "GROCERY", self.source, None,
                                                        self.out / "GROCERY")[2])


if __name__ == "__main__":
    unittest.main()
