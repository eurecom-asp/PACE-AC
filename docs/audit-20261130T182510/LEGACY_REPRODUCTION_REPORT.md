# Historical waveform and result checks

The full V4 runner used alpha 0.4, gamma 0.7, top-k 4, strides 5, full-space retrieval and the squared value of POT's already squared Euclidean distance. We compared archived full and no-UOT audio with fresh outputs using the same utterance and target, with no time alignment or gain adjustment. Error values use signed PCM scaled by 32768.

| Debug field | Historical | Prior GPU legacy | Prior CPU legacy |
|---|---|---|---|
| mean_edit_minus_src_norm | 1.9242241382598877 | 1.9234827756881714 | 1.9237679243087769 |
| mean_top1_distance | 0.268547385931015 | 0.2685461938381195 | 0.2685476839542389 |
| mean_out_minus_query_norm | 44.4780387878418 | 44.47799301147461 | 44.46979904174805 |

For ABA_arctic_a0034 to Chinese, historical and fresh CPU/GPU outputs share 16 kHz mono and 74,880 samples. The prior GPU comparison gave correlation 0.999998500, MAE 0.000117982, RMSE 0.000286544. The CPU comparison gave 0.999328473, 0.001008061, 0.006004095, respectively. Both PCM comparisons differed. Historical and current debug differences and audio SHA256 are kept in the evidence.

| Variant vs historical WAV | Pairs | Mean correlation | Minimum correlation | Mean MAE | Mean RMSE | PCM matches |
|---|---|---|---|---|---|---|
| A | 120 | 0.99910532 | 0.97008020 | 0.0004250 | 0.0021765 | 0 |
| D | 120 | 0.99658730 | 0.87265769 | 0.0008390 | 0.0043125 | 0 |

The current dev basis, all six banks, encoder, vocoder and original runner have recorded hashes. Both compared configurations used the release encoder preprocessing and local archived artifacts. The Stage 2 only differences also occur without a UOT step. The observed variation cannot uniquely identify a basis, hardware difference or preprocessing change. The April full directory's most recent metadata references a no-gender-decorrelation basis with done=0, skipped=5000. Its provenance cannot identify the basis used for the actual archived WAVs. The August four-fold configuration and its 1,230/1,250/1,250/1,270 pairs describe a separate speaker-disjoint protocol.

The archived 5,000-pair August merged row gives WER 16.0348%, CER 8.3008%, STOI .802013, ECAPA .582669, Resemblyzer .800261 and accent accuracy 38.96%. The same folder's April evaluator summaries give 15.8582%, 8.1834%, .802013, .582812, .800261 and 38.96%, respectively. Those table versions and their differing WER/CER remain separate. They are archived measurements, independent of the 120-pair diagnostic.
