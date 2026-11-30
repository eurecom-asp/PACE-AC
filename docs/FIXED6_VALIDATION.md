# Fixed6 paired validation

One thousand 16 kHz mono source recordings were each converted to their five alternative accents. Both variants used the fixed6 manifest, frozen WavLM-Large layer 6, the same six 50,000-frame banks, dev rank-four basis, prematched HiFi-GAN, alpha .4, gamma .7, top-k 4, reg .01, reg_m .1 and separate strides of 5. The historical paper table and the matched current validation have distinct provenance.

| Solver | Attempted | Generated | Failed generation | Converged | Iteration-limit nonconvergence | Numerical failure | WER | CER | STOI | ECAPA | Resemblyzer | Target hits | Target probability | Pair runtime sum (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| legacy | 5000 | 5000 | 0 | 0 | 0 | 5000 | 16.097% | 8.400% | 0.802013 | 0.555697 | 0.800263 | 1954/5000 | 0.277850 | 3055.21 |
| recommended | 5000 | 5000 | 0 | 5000 | 0 | 0 | 16.061% | 8.348% | 0.801969 | 0.555780 | 0.800376 | 1947/5000 | 0.277784 | 1062.36 |

Legacy can emit a waveform following numerical failure. The two failure columns for transport are disjoint. Content metrics are macro means of per-pair errors against source Whisper-base transcripts. CPU/GPU pair times include feature/cache access, transport, retrieval, synthesis and output I/O. Wall times include setup. The first run populated 976 source-feature cache entries and reused 24 existing ones. The second reused all 1,000. These timings reflect different cache states.

## Matched differences

Across 5,000 matched scored pairs, recommended minus legacy was -0.036 percentage points WER, -0.052 points CER, -0.000044 STOI, +0.000083 ECAPA, +0.000113 Resemblyzer, -0.140 points target accuracy and -0.000066 target probability. No equivalence margin or perceptual evaluation was specified.

The regenerated legacy waveforms were compared to 5,000 archived waveforms by utterance/target key. Exact PCM matches: 0. Mean aligned waveform correlation: 0.998435. Mean absolute error in normalized amplitude: 0.0005044. The archived August evaluation reports 16.0348% WER, 8.3008% CER, .802013 STOI, .582669 ECAPA, .800261 Resemblyzer and 38.96% target accuracy. The source of the original final basis remains unresolved.

[Aggregate CSV](fixed6_overall_summary.csv) · [Per-accent CSV](fixed6_per_accent_summary.csv) · [Manuscript discrepancies](audit-20261130T182510/MANUSCRIPT_DISCREPANCIES.md)
