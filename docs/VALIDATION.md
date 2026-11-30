# Release validation

The full fixed6 experiment and the earlier 120-pair diagnostic have separate evidence. The engineering checks include 25 original tests and 18 release tests. All 28 archived paired speaker-cluster bootstrap rows were recomputed using 10,000 resamples on the original fold scores and matched numerically. The hosted GitHub workflow awaits publication. [Full fixed6 results](FIXED6_VALIDATION.md)

# Release candidate validation

On 30 November 2026 the numerical release candidate passed 25 unit tests, including the real POT backend, historical output regression, a scalar analytic low-mass solution, subspace preservation and explicit failure-policy checks. We ran the fixed 120-pair manifest on one H200 NVL MIG instance. Historical legacy emitted 120 WAVs with 120 numerical failures. POT stabilized rejected 120 failed alignments. Historical and manuscript log-domain completed 120 converged alignments each. Stage 2 alone generated 120 control WAVs.

For fresh work with the historical cost and bank, use `--uot-solver log-domain`; for historical replay, use `legacy`. Each conversion records the actual warning and convergence status separately from audio generation. The [validation report](audit-20261130T182510/VALIDATION_REPORT.md), [numerical audit](audit-20261130T182510/UOT_NUMERICAL_AUDIT.md) and [historical reproduction report](audit-20261130T182510/LEGACY_REPRODUCTION_REPORT.md) document the protocol, versions, denominators and limits.

# Earlier source-package checks

This validation was performed on the release candidate assembled from the supplied source archive; it is not a reproduction of the published experiment.

| Check | Result |
|---|---|
| Python AST syntax check | PASS (38 files) |
| Shell syntax (`bash -n`) | PASS (2 files) |
| Core pytest tests | 9 passed, 1 skipped |
| Real POT solver | SKIPPED (POT unavailable in the test environment; the transport cost/geometry test uses a stub solver) |
| Main CLI help checks | PASS (8 entry points listed below) |
| Portable manifest integrity | PASS (5,000 pairs; 1,000 sources; four-fold partition equality) |
| Known private server path string scan | PASS (no private filesystem prefixes in public text files) |
| Full pretrained encoder/vocoder conversion | NOT RUN (weights, banks and audio not supplied) |
| Historical paper metric reproduction | NOT VERIFIED |
| Manuscript-specification profile metric reproduction | NOT VERIFIED |

Unit test environment: Python 3.13.5, torch 2.10.0+cpu, torchaudio 2.10.0+cpu. The recommended deployment requirements target Python 3.10 and torch/torchaudio 2.3.1, so a smoke test in that environment is still necessary. Tests validate small synthetic features and protocol consistency, not numerical equivalence on real audio.

Checked `--help`: `run_pace_ac.py`, `convert.py`, `build_banks.py`, `build_banks_provenance.py`, `reproduction/prepare_crossfit.py`, `reproduction/run_crossfit.py`, `reproduction/run_operating_points.py`, `scripts/check_artifacts.py`.

Before publishing: confirm the source-to-paper mapping, the license, rights to distribute protocol identifiers, and the original basis/bank/model provenance. Before claiming results: run the smoke test in README, inspect successful output and compare the verified operating points with the archived result records. Use a fresh output directory for each run.
