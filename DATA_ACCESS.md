# Data and design access

This candidate does not redistribute provider data, row-level outputs, model objects, or restricted study mappings. Obtain each provider asset directly through the provider's current access route and follow the terms that apply to your account and use. The expected provider files and SHA-256 values are in `engine/source/LOCAL_REPRO_BINDINGS.example.json` and `LOCAL_ASSETS_REQUIRED.csv`.

| Market | Inputs | Access route and outstanding rights status |
|---|---|---|
| Grocery / CompleteJourney | Provider transactions, products archive, and promotions file | Obtain the package from its provider/CRAN route and verify each locked SHA-256. The promotions file is SHA-checked only; the scientific route does not decode it. Underlying provider rights for redistribution are not established here. |
| Grocery fixed design | `GROCERY_99_FROZEN_CANDIDATE_REFERENCE.csv` | Required, restricted design. Obtain it from the author/editor controlled route and verify SHA-256 `0dbad50666ad898e72ff6875b56091bda2b1d7d63fc0755aba7f0936391855d4`. It is intentionally excluded from this package and must not be guessed or regenerated. |
| H&M | Competition transactions ZIP and articles CSV | Obtain through the competition provider under its current rules. Do not redistribute source data or participant-linked outputs. The precise application of competition sharing terms to any public code release remains for the rights holder to confirm. |
| X5 RetailHero | Provider competition archive, including products data | Obtain from the provider's current data route. Candidate mapping is regenerated from provider products; no mapping values are shipped. Redistribution permission for the data is not established here. |
| REES46 | Seven monthly provider CSV.GZ files | Obtain from the provider. The candidate includes the frozen path-independent study config, not event data. Dataset redistribution permission is not established here. |

## Local setup

1. Copy `engine/source/LOCAL_REPRO_BINDINGS.example.json` to the ignored local file `engine/source/LOCAL_REPRO_BINDINGS.json`.
2. Replace provider placeholders and set `designs.grocery_retained_design.path` to the authorized local fixed-design file. Keep every locked SHA-256 unchanged.
3. Run `python CHECK_LOCAL_ASSETS.py` to verify the source and design locks without printing local paths in its receipt.

The author has approved MIT for original project code only. That approval does not cover provider data, restricted designs, or third-party dependencies. See `LICENSE_SCOPE.md`; each dependency retains its own license. No data or dependency binaries are bundled.
