#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
p=${PYTHON:-python}
input=${1:-examples/source.wav}
output=${2:-outputs/demo.wav}
assets=${PACE_ASSET_DIR:-"$root/assets"}
ck=${PACE_CHECKPOINT_DIR:-"$root/checkpoints"}
"$p" -c 'import numpy,scipy,ot,torch,torchaudio; print("PyTorch",torch.__version__,"CUDA",torch.cuda.is_available())'
"$p" "$root/scripts/download_models.py" --inference-only --output-dir "$ck"
"$p" "$root/scripts/check_assets.py" --asset-dir "$assets"
[[ -f "$input" ]] || { echo "Supply a source WAV you have permission to use as the first argument." >&2; exit 2; }
"$p" "$root/scripts/convert.py" --input "$input" --target-accent korean --output "$output" --asset-dir "$assets" --checkpoint-dir "$ck"
