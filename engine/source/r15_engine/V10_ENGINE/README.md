# IJF V10 private executable candidate

Status: `PARTIAL_CANDIDATE_REQUIRES_RESEARCHER_REVIEW`. The code is based on the SHA-verified V9 candidate baseline `35cc1cdefbbb64ad88e9632950667759f9c76833e4b12c04bef0d1b996605268` with the engineering/analysis additions listed in the return package's `LOG/FIX_LOG.csv`.

## Entry points

- `RUN_V10_FULL.bat`: primary one-click V10 downstream run, fresh analysis and status report.
- `RUN_ALL_FOUR.bat`: four-market route entry retained for compatibility.
- `RUN_TESTS.bat`: adapter, negative-gate, frozen-engine and V10 H3 bootstrap regression suite.

Provider RAW, machine-local source bindings, private event/household outputs and caches are not included. Copy the `.example.json` config files to local bindings and set verified private RAW locations before running on an authorized private machine. Do not commit those local binding files.

The candidate does not modify R11/R12, retrain models, restore deleted expert models, or authorize public release. Grocery/HM results remain candidate/diagnostic; X5 H3 remains post-hoc; three source-blocked claims remain unresolved. See `SCIENCE_LOCK_V9.md` and the paired return report before any use.
