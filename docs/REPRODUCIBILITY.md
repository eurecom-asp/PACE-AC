# Reproducibility

## Fixed protocols

Point `PACE_DATA_ROOT` at the directory containing the speaker folders. The full fixed6 manifest maps 1,000 sources to five alternative accents (5,000 pairs). The sweep uses 300 sources (1,500 pairs). Use the committed jobs in their original order. Keep the model hashes, asset hashes, profile, solver and evaluation version with each result. A local rebuild produces a distinct asset set. [Full protocol](../protocols/jobs_full.csv) · [Sweep protocol](../protocols/jobs_sweep.csv) · [Model and data preparation](DATA_AND_MODELS.md)

```bash
bash reproduction/reproduce_main.sh --data-root "$PACE_DATA_ROOT" --device cuda:0
bash reproduction/reproduce_ablation.sh --data-root "$PACE_DATA_ROOT" --device cuda:0
bash reproduction/reproduce_gamma_sweep.sh --data-root "$PACE_DATA_ROOT" --device cuda:0
bash reproduction/reproduce_solver_comparison.sh --data-root "$PACE_DATA_ROOT" --device cuda:0
```

Main covers Stage 1 alone, controlled fusion, Stage 2 alone, reference replacement and original-WavLM retrieval in the manuscript specification. Use `--only controlled_fusion` for one operating point, `--uot-solver legacy` for historical solver behavior, or `--max-jobs 1` for an entry-point check. The ablation suite also includes historical full-space **Stage 1** UOT. The gamma sweep uses 0.3, 0.5 and 0.7. Give each run a fresh output directory and score it separately. [Evaluation](EVALUATION.md)

## Speaker-disjoint evaluation

```bash
bash reproduction/reproduce_speaker_disjoint.sh --data-root "$PACE_DATA_ROOT" --device cuda:0
```

Each of the four folds holds out six speakers and fits the basis and banks on the other 18. The fold sizes are 1,230, 1,250, 1,250 and 1,270 pairs. The workflow retains no-edit resynthesis and retrieval-source provenance. For complete scoring, install the evaluation dependencies, download all evaluation weights, and supply corpus transcripts or use `--transcript-dir` to point to fold transcript JSONL files. The secondary Whisper-small utterance classifier is cross-fitted by speaker. Paired bootstrap comparisons resample speaker clusters 10,000 times. Existing metadata and embeddings can be passed via `--metadata` and `--embedding-dir`. [Fold manifests](../protocols/crossfit)

## Implementation differences

| Setting | Validated historical-v4 implementation | Manuscript specification |
|---|---|---|
| Stage 1 gain and cost | Alpha 0.4. The code squares the projected squared-Euclidean distance again. | Alpha 1.0 and squared Euclidean distance. |
| Stage 2 retrieval | Full WavLM-space cosine ranking and full-vector gathering. | Accent-space ranking and full-vector gathering. |
| Striding | Independent Stage 1 downsample and Stage 2 matching stride, both 5. | The text does not specify these strides. The research profile sets both to 1. |
| Basis fitting | Frame standardization, PLS-DA, QR, gender-direction removal and QR. Inference uses raw features. | Gender-direction removal is unspecified. An optional [ablation fitter](../reproduction/fit_subspace_ablation.py) accepts `--no_gender_decorrelation`. |

Both profiles use WavLM-Large layer 6, 1,024 features, a rank-4 basis, top-k 4, gamma 0.7 and UOT regularizers 0.01 and 0.1. The log-domain solver retains the original entropy objective, mass normalization, 1,000-iteration cap, tolerance 1e-6 and barycentric epsilon 1e-8. Legacy retains the behavior of POT 0.9.3 after numerical failure. The manuscript profile and stabilized POT solver remain explicit research options. Results from the historical configuration do not establish performance for the manuscript profile. [Default configuration](../configs/default.yaml) · [Historical parameters](../configs/historical-v4.json) · [Manuscript parameters](../configs/manuscript.json)

The fixed6 validation locked the archived dev basis. A later historical command selected a basis without gender decorrelation and skipped all 5,000 existing WAVs, leaving their original basis unresolved. Earlier embedding launchers also used temporal block averages. The release rebuild uses layer-6 frames. Original fit ordering and evaluation overlap in the historical bank are unresolved.

The August merged row reports WER 16.0348%, CER 8.3008%, STOI 0.802013, ECAPA 0.582669, Resemblyzer 0.800261 and target accuracy 38.96%. April summaries differ in WER and CER. The published SECS of 0.583 rounds to the archived ECAPA score, although the manuscript names Resemblyzer. The original April accent evaluator revision is unknown. [Matched release results](VALIDATION.md)

## External baselines

Archived DART and MLV summaries each cover 4,000 pairs. Their exact training configurations, checkpoints and end-to-end generation could not be tied to the archived outputs. Their historical results use a different denominator from the 5,000-pair PACE-AC validation.

The optional protocol generator accepts a new source pool and writes dataset-relative jobs tables and a sampling summary. Published results use the committed manifests. [Protocol generator](../reproduction/prepare_fixed6_protocol.py)

## Deriving source lists

For either jobs CSV, keep the first row for each source in original order. The original source-key columns are speaker (`src_spk`), speaker plus slash plus the filename stem, accent (`src_acc`), and `wav_rel`. The earlier diagnostic uses the first evaluated source per speaker and all five targets. Sort by source accent, speaker, and target to recover its original ordering. The committed fold manifests and speaker labels are preserved; their redistribution scope awaits institutional review.
