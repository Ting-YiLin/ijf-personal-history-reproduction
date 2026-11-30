# IJF RAW4 V6 final fusion candidate

Private review candidate based on the V5 source archive. It does not modify or replace frozen R11, and it is not an approved release.

On Windows, create local-only copies of the `CONFIG/LOCAL_*.example.json` files, bind the verified provider RAW sources and execution tools, then run `RUN_ALL_FOUR.bat`. The evidence directory defaults to the sibling `WORKPACK/EVIDENCE`; set `IJF_V6_EVIDENCE_DIR` when it is elsewhere. The four routes write independent receipts. Exit codes are 0 for full formal completion, 3 for partial or candidate diagnostics, 4 for blocked sources, and 2 for engineering or integrity errors. A global code 0 requires four formal markets.

Run `RUN_TESTS.bat` before execution. It compiles the package, checks adapter equivalence against the recovered scorer, verifies that EVAL labels cannot change the H&M TUNE choice, runs the frozen X5 arithmetic/temporal/bootstrap tests, and exercises source, candidate-set, lambda-reference, output-hash, and aggregate-exit failure gates. These tests use small synthetic inputs and do not read provider event data.

Grocery uses the exact recovered B1 scoring primitives and TUNE-only rule with a retained 99-group posthoc design reference. Fresh RAW event construction produced 40,574 EVAL events versus the R11 denominator of 40,474; the route reports diagnostic candidate metrics and preserves that mismatch. H&M reuses the exact 225-group and event builders and the exact recovered EVAL scorer. Its RAW reconstruction yielded the R11 222-group and 292,846-event denominator; the configuration remains `diagnostic_only=true`, and the historical lambda crosswalk is validation evidence rather than original checkpoint bytes. H&M results therefore remain diagnostics. X5 retains the V5 H2 and H3 routes; H3 remains sensitivity analysis. REES46 retains its V5 RAW-to-results route.

The runnable candidate needs the separately held workpack evidence and local source bindings. It contains no provider RAW, customer or event rows, private binding files, absolute source paths, generated caches, wheels, credentials, or runtime environment image.
