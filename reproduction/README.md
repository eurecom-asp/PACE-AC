# Experiment entry points

Set PACE_DATA_ROOT to the speaker audio tree. Install the historical assets or a documented rebuilt equivalent. Each run takes --data-root, --checkpoint-dir, --asset-dir, --device, --output-dir and a diagnostic --max-jobs limit. Full validation uses the unmodified manifest and no limit.

```bash
bash reproduction/reproduce_main.sh --data-root "$PACE_DATA_ROOT" --device cuda:0
bash reproduction/reproduce_ablation.sh --data-root "$PACE_DATA_ROOT" --device cuda:0
bash reproduction/reproduce_gamma_sweep.sh --data-root "$PACE_DATA_ROOT" --device cuda:0
bash reproduction/reproduce_solver_comparison.sh --data-root "$PACE_DATA_ROOT" --device cuda:0
python evaluation/evaluate_all.py --runs-root outputs/main --output-dir outputs/main-eval --device cuda:0
bash reproduction/reproduce_per_accent.sh --results-dir outputs --output-dir outputs/tables
bash reproduction/reproduce_speaker_disjoint.sh --data-root "$PACE_DATA_ROOT" --device cuda:0
```

Main and ablation cover Stage 1 alone, controlled fusion, Stage 2 alone and full reference replacement. The original-WavLM retrieval comparison explicitly uses the manuscript profile with full-space Stage 2 search. The historical full-space UOT ablation changes Stage 1. Gamma sweeps use .3, .5 and .7. Set --uot-solver legacy when targeting historical numerical behavior.

Four-fold reconstruction extracts embeddings, fits fold-specific subspaces and provenance-bearing banks, synthesizes edited and no-edit speech, and retains retrieval provenance. Existing --metadata and --embedding-dir can be supplied. The corpus transcript tree (or --transcript-dir with archived JSONL records), evaluation checkpoints, and full fold counts are required for bootstrap scoring. Independent Whisper-small utterance evaluation is a separate cross-fitted classifier. The archived fold bootstrap resamples speaker clusters with paired comparisons. DART/MLV have archived metrics but lack verified end-to-end training code, exact configurations and model weights. [Baseline evidence](../docs/BASELINES.md)

To run only the recommended 5,000-pair operating point, pass `--only controlled_fusion` to reproduce_main.sh. Inference reuses consecutive source features across the five targets.
