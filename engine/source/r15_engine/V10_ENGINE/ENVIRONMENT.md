# Observed private execution environment

- Python: 3.13.6
- Packages used by the verified interpreters: NumPy 2.5.1, pandas 2.3.3, pyreadr 0.5.9, scikit-learn 1.9.0, matplotlib 3.11.0
- All run-local temporary files are placed under that run's `TEMP` directory by the orchestrator.
- A missing `pyreadr` dependency in the default interpreter was repaired in the local environment; no science source, threshold, or model was changed.
- Runtime binaries, wheels, raw data, caches, and local source bindings are not included in the candidate package.

The candidate is source-complete for the recovered routes but is not a portable environment image. A reviewer must separately bind provider RAW sources, the locked local execution settings, and the V6 evidence directory.
