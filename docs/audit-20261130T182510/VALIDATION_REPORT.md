# Matched-subset validation

30 November 2026, Europe/Paris. We selected the first protocol utterance per source speaker in archived row order, explicitly retaining ABA_arctic_a0034, and selected all five other accents. There were 24 unique speakers, 24 utterances, 120 distinct directed pairs, and 20 pairs per target accent. All arms used the published diagnostic manifest, cached WavLM layer 6 source features, a fixed dev rank-four basis, the same pretrained vocoder and six archived banks. Input features for the GPU arms were extracted on the same GPU type. No model was trained.

A = historical legacy, B = historical POT stabilized, C = historical log-domain, D = historical Stage 2 only, E = manuscript formula with log-domain. No failure fallback was used. For B every failed solve produced a receipt and no audio. For D transport is inapplicable. The durable per-pair diagnostic stream decouples generation from convergence.

| Arm | Generated | UOT converged | Numerical failures | WER | CER | STOI | ECAPA | Resemblyzer | Target correct | Mean target probability |
|---|---|---|---|---|---|---|---|---|---|---|
| A | 120/120 | 0 | 120 | 0.1430 | 0.0568 | 0.7938 | 0.5473 | 0.7991 | 0.4583 | 0.2896 |
| B | 0/120 | 0 | 120 | — | — | — | — | — | — | — |
| C | 120/120 | 120 | 0 | 0.1413 | 0.0576 | 0.7938 | 0.5477 | 0.7996 | 0.4583 | 0.2903 |
| D | 120/120 | 0 | 0 | 0.1404 | 0.0569 | 0.7937 | 0.5475 | 0.7997 | 0.4500 | 0.2905 |
| E | 120/120 | 120 | 0 | 1.1623 | 0.8118 | 0.6052 | 0.3046 | 0.6054 | 0.3167 | 0.2348 |

| Arm | Mean Stage 1 shift | Zero / low rows | Row denominator | Generation wall s | Peak CPU MiB | Peak allocated GPU MiB |
|---|---|---|---|---|---|---|
| A | 2.1157 | 783 / 2377 | 4575 | 31.1924 | 2985.1328 | 1448.4800 |
| B | — | 128 / 1036 | 4575 | 15.9336 | 2980.8203 | 1271.8730 |
| C | 1.6348 | 0 / 361 | 4575 | 32.1126 | 3126.6133 | 1446.8159 |
| D | 0.0000 | — | 0 | 7.5362 | 2983.1211 | 1448.4839 |
| E | 0.4270 | 0 / 257 | 22590 | 98.1745 | 3458.7969 | 1942.0796 |

WER and CER are arithmetic means of the per-pair edit rate between the normalized source and generated Whisper-base transcripts. Insertions can yield WER above 1 (E median 1.0, maximum 5.0). STOI uses the common waveform length. The separate speaker measures compare source and converted audio, using Resemblyzer and ECAPA with batch size 1 to avoid duration-pad effects. Accent scoring uses the first 12 seconds and the archived DistilHuBERT snapshot `0f2278352fca960771fd476bec4a6e61a28cda3c`; labels 0–5 map to Arabic, Hindi, Korean, Mandarin/Chinese, Spanish and Vietnamese. The August evaluation archived that revision. April logs identify the model and resolve main, without an immutable April revision. Whisper-base used the official SHA256-verified checkpoint; its decoder language was English. A deterministic seed per utterance/target was shared across variants.

## Paired interpretation

For C minus A the paired change in target accuracy is +0.00000 [-0.02500, +0.02500]; WER -0.00166 [-0.01680, +0.01135]; STOI -0.00008 [-0.00041, +0.00026]. For D minus C, target accuracy is -0.00833 [-0.02500, +0.00000]; WER -0.00096 [-0.01288, +0.01042]; ECAPA -0.00017 [-0.00169, +0.00131]. Values in brackets are percentile intervals from 5,000 paired speaker-cluster bootstrap replicates (seed 20261130). A and C each had 55 correct targets. C and D disagreed on target correctness for one of 120 pairs. This diagnostic offers limited evidence for an incremental Stage 1 accent benefit. It was not designed as an equivalence trial. Average waveform correlation was 0.97126 for A/C and 0.96025 for D/C.

## Execution and evidence

The final 25 tests passed with zero failures and zero skips. CPU single-pair diagnostics and small synthetic analytic/POT comparisons preceded GPU execution. GPU job 115271 profiled each arm on one pair before the 120-pair run, using a single H200 NVL MIG 1g.18gb, two CPU threads and one conversion worker. POT A/B ran on CPU. C/E used float64 log reductions on the assigned device while retaining original NumPy/POT cost construction. Each variant used a fresh destination. The resource-only replay, job 115279, used one fresh process per arm and cached features. CPU peak is process RSS; GPU peak is allocated PyTorch bytes, excluding driver reservations. Runtime is the original variant wall time including model setup; per-accent time sums cover the conversions only. Failed B resource figures include attempted solves.

Job 115277 scored all 480 generated WAVs on one GPU. Earlier evaluation attempts stopped during setup (ECAPA's internal hub path and ffmpeg PATH). They contributed zero scores. The isolated runtime used Python 3.10, NumPy 1.26.4, SciPy 1.10.1, POT 0.9.3 and torch/torchaudio 2.3.1; evaluation used Whisper 20231117, jiwer 4.0.0, pystoi 0.4.1, Resemblyzer 0.1.4, SpeechBrain 1.0.3 and transformers 4.41.2. The shared environment remained intact. Source transcripts served as ASR references. Human ratings were not collected.

[SOLVER_COMPARISON.csv](SOLVER_COMPARISON.csv), [per-target results](SOLVER_COMPARISON_PER_ACCENT.csv) and [paired comparisons](PAIRED_COMPARISON.csv) include denominators. Row fractions pool available transport rows. For invalid POT plans those counts describe returned numerical values only. Low rows include zeros. Nonconverged-without-numerical-error and numerical-failure counts are disjoint. Missing audio metrics have empty cells.
