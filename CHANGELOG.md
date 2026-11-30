# Changelog

## Full fixed6 validation

- Added matched 5,000-pair results for each solver, target-specific metrics, waveform comparisons and explicit historical provenance.

## SLT 2026 public release preparation

- Based on the SHA256-verified RC2 archive. Added portable installation, checkpoint verification, local asset import and reconstruction, single and batch inference, evaluation exports and fixed-protocol entry points.
- Selected historical-v4 with log-domain transport for public inference. Explicit legacy retains POT warning/output behavior. Preserved the manuscript specification comparison and RC2 diagnostic records.
- Mixed multichannel input to mono before resampling; mono processing and the transport/retrieval/synthesis equations retain RC2 behavior.
- Added private-path scanning, English CLI text, published-source model provenance and local release tests. The dated source map describes RC2; release history is recorded in Git.

## 2026-11-30 — numerical audit release candidate

- Retained historical V4 defaults and added explicit POT stabilized and float64 log-domain solver options.
- Added per-conversion numerical and generation receipts, residual checks and explicit failure policies.
- Added regression, underflow and runner-policy tests and a fixed 24-speaker, 120-pair manifest.
- Audited archived waveforms and evaluator provenance. Recorded subset scores, paired comparisons, resource profiles and publication gates in the dated validation reports.
