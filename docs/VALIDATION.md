# Validation

The release validation used the full fixed6 protocol: 1,000 mono 16 kHz recordings, five alternative targets per source, one locked dev rank-4 basis, the same six 50,000-frame banks and the same frozen checkpoints. Both solvers generated and scored all 5,000 pairs. The recommended log-domain solver converged in 83–122 iterations (median 98). Legacy returned a waveform after numerical failure on all 5,000 pairs. The iteration-limit count was zero for both. [Overall results](fixed6_overall_summary.csv) · [Per-target results](fixed6_per_accent_summary.csv)

| Measurement | Legacy | Log-domain |
|---|---:|---:|
| Target hits | 1,954 / 5,000 | 1,947 / 5,000 |
| Mean target probability | 0.277850 | 0.277784 |
| Generation wall time | 51 min 02 s | 17 min 49 s |

Both arms used one H200 NVL MIG slice. Legacy populated 976 source-feature cache entries and reused 24; log-domain reused all 1,000. The timings reflect those different cache states. A separate public-launcher run from the extracted release recomputed source features in 30 min 26 s. All 5,000 solver statuses and WAV SHA256 values matched the first log-domain run.

The released test suite contains 43 tests. Clean-environment acceptance included real CPU and CUDA conversion, both speaker-similarity metrics, the six-way accent classifier, Whisper-base scoring and STOI. Lightweight CI runs without model downloads. [Test workflow](../.github/workflows/tests.yml)

The repository cleanup was checked against the merged release on CPU and on the same H200 MIG device. Each device produced six matched WAVs across the single-file, batch (both solvers), and instrumented conversion cases. All WAV bytes and intermediate feature hashes matched. All seven objective scores matched on both fixed scoring examples. The 5,000-pair results above come from the earlier full run.

The archived paper WAVs and the current legacy validation had mean aligned waveform correlation 0.998435 and zero exact PCM matches across 5,000 pairs. The original paper basis and reported speaker-score definition remain unresolved. No perceptual or equivalence test was performed. [Matched metrics](../README.md#results) · [Implementation differences](REPRODUCIBILITY.md#implementation-differences)
