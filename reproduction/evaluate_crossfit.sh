#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 4 ]]; then
  echo "Usage: $0 CROSS_FIT_DIR METADATA_CSV WAV_ROOT TRANSCRIPTS_FOLDS_DIR" >&2; exit 2
fi
CF=$(realpath "$1"); META=$(realpath "$2"); WAV=$(realpath "$3"); TEXT=$(realpath "$4")
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
EV="$CF/auto_eval_v2"
E=evaluation/crossfit
CK=${PACE_CHECKPOINT_DIR:-checkpoints}
BASE="$CK/whisper/base.pt"
SMALL="$CK/whisper/small.pt"
ACC="$CK/accent/0f2278352fca960771fd476bec4a6e61a28cda3c"
"$PYTHON" "$E/00_prepare_eval.py" --crossfit-dir "$CF" --metadata "$META" --wav-root "$WAV" --transcripts-dir "$TEXT"
"$PYTHON" "$E/01_score_objective.py" --manifest "$EV/objective_conditions.csv" --whisper-model "$BASE" --out "$EV/objective_scores.csv"
"$PYTHON" "$E/02_eval_hf_accent.py" --manifest "$EV/accent_conditions.csv" --model "$ACC" --out-dir "$EV/hf_current_classifier"
"$PYTHON" "$E/03_eval_whisper_utt_crossfit.py" --model "$SMALL" --real-manifest "$EV/real_speech_24spk.csv" --converted-manifest "$EV/accent_conditions.csv" --fold-map "$EV/fold_map_standard.csv" --cache-dir "$EV/whisper_small_cache" --out-dir "$EV/independent_whisper_utt"
"$PYTHON" "$E/04_cluster_bootstrap.py" --scores "$EV/objective_scores.csv" --metrics gt_wer,gt_cer,source_vs_output_wer,source_vs_output_cer,stoi_source_output,secs_source_output --reps 10000 --out "$EV/bootstrap_objective.csv"
"$PYTHON" "$E/04_cluster_bootstrap.py" --scores "$EV/hf_current_classifier/predictions.csv" --metrics target_hit,target_prob,source_hit,source_prob --reps 10000 --out "$EV/bootstrap_hf_classifier.csv"
"$PYTHON" "$E/04_cluster_bootstrap.py" --scores "$EV/independent_whisper_utt/predictions.csv" --metrics target_hit,target_prob,source_hit,source_prob --reps 10000 --out "$EV/bootstrap_independent_whisper_utt.csv"
"$PYTHON" "$E/05_paired_cluster_bootstrap.py" --eval-dir "$EV"
