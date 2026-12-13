# Reproduction materials for *How Much Does Personal History Add?*

This public repository contains an executable, author-prepared reproduction candidate for the frozen R20.5 analysis underlying the December 2026 working paper by **Ting-Yi Lin**. It does not include provider raw data or the restricted Grocery fixed design. The candidate has not been run end-to-end from provider data to every table and figure in the current manuscript. The paper's Data and code availability section describes the separate author-side checks and their limits; these checks are not independent third-party verification.

## Start

1. Read `LICENSE_SCOPE.md` and `DATA_ACCESS.md`. Acquire provider files and the Grocery fixed design through authorized routes.
2. Copy `engine/source/LOCAL_REPRO_BINDINGS.example.json` to `engine/source/LOCAL_REPRO_BINDINGS.json`; set local paths while preserving the hashes. Keep that file private.
3. Use Python 3.13.6. Run `engine/source/SETUP_REPRODUCE.bat` on Windows to install the pinned environment, then `python engine/source/verify_environment.py` and `python CHECK_LOCAL_ASSETS.py`.
4. Run `engine/source/RUN_REPRODUCE.bat --selftest` for synthetic and negative checks. A formal raw-data run starts only when the locked local inputs are available and will fit models as required by the reproduction design.

## Continue an existing run

Pass `--resume-from <SAME_RUN_ROOT>` to `engine/source/run_reproduce.py`. The runner checks that source and environment fingerprints match. It retains the same run directory and delegates model checkpoint reuse to per-fit source, feature, code, and environment signatures. Do not combine `--resume-from` with `--out` or delete/move checkpoints.

## Current verification boundary

Raw reader and event/feature equivalence have been checked on the supplied author-side run. The Grocery RDS/RDA runtime uses MIT `rdata==1.1.0`; promotions are hash-checked without decoding. This verifies the reader conversion and event adapter, not an independent complete public reproduction of the paper. Rights for provider data and public release of restricted designs remain subject to their holders' terms.

## Fresh-run verification

Run the locked raw-data entry from a clean checkout with authorized local inputs. `verification/CHECK_FRESH_R205.py` compares new-run table, plot and B07 results against the frozen paper targets, not against archived predictions. The semantic table selector schema is supplied under `engine/source/references/final_targets/` for comparison only. Run `engine/source/stage2_table_gate.py --run <new-run> --out <new-run>/FINAL_VALIDATION` before the paper comparator; the legacy gate status is not the R20.5 decision. The original HGB-26 isolated branch and numerical supplement checks also use fresh results.

### S9.4 same-run closure

For the V25 cloud preparation path, bind the official H&M transactions CSV verified by its content SHA-256 and supply the hash-locked Grocery design as a private external input. From the repository root, use the locked environment to prepare S9.4 after an existing run has produced its two grid9 pair files, and before creating the table trace:

    python engine/source/run_s94_grid12.py --run <new-run>

This command runs the two grid12 sensitivity routes, writes the aggregate, and locks its actual bytes before comparison. The main science run and HGB models have separate entry points. For the same-run lambda and S6.2 table inputs used by V25, run `v4_acceptance.build_lambda_summary(run)` and `v4_acceptance.build_s62_summary(run)` before invoking stage 2 under the same locked environment. The acceptance tolerances remain those of `verification/CHECK_FRESH_R205.py`.
