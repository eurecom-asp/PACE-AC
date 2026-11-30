#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
python_cmd=${PYTHON:-python3}
venv="$root/.venv"
backend=auto
evaluation=0
dev=0
while (( $# )); do
    case "$1" in
        --venv) venv=$2; shift 2 ;;
        --cpu) backend=cpu; shift ;;
        --cuda) backend=cu121; shift ;;
        --evaluation|--eval) evaluation=1; shift ;;
        --dev) dev=1; shift ;;
        -h|--help) echo 'Usage: setup.sh [--cpu|--cuda] [--venv DIR] [--evaluation] [--dev]'; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done
[[ $(uname -s) = Linux && $(uname -m) = x86_64 ]] || { echo 'Validated platform: Linux x86_64.' >&2; exit 2; }
"$python_cmd" -c 'import sys; assert sys.version_info[:2] == (3,10), "Select Python 3.10 with PYTHON=/path/to/python3.10"'
if [[ $backend = auto ]]; then
    if command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; then backend=cu121; else backend=cpu; fi
fi
if (( evaluation )) && ! command -v ffmpeg >/dev/null; then echo "Install the ffmpeg executable before installing the evaluation extras." >&2; exit 2; fi
unset PYTHONPATH
export PYTHONNOUSERSITE=1
if [[ -e "$venv" && ! -f "$venv/pyvenv.cfg" ]]; then echo "Refusing to install outside a virtual environment: $venv" >&2; exit 2; fi
"$python_cmd" -m venv "$venv"
p="$venv/bin/python"
"$p" -m pip install 'pip==24.3.1' 'setuptools==79.0.1' 'wheel==0.45.1'
"$p" -m pip install 'torch==2.3.1' 'torchaudio==2.3.1' --index-url "https://download.pytorch.org/whl/$backend"
"$p" -m pip install -r "$root/requirements.txt"
if (( evaluation )); then "$p" -m pip install --no-build-isolation -r "$root/requirements-eval.txt"; fi
if (( dev )); then "$p" -m pip install -r "$root/requirements-dev.txt"; fi
"$p" -m pip install --no-build-isolation -e "$root"
"$p" -m pip check
"$p" -c 'import numpy,scipy,ot,torch,torchaudio; print(numpy.__version__,scipy.__version__,ot.__version__,torch.__version__,torchaudio.__version__,"CUDA available:",torch.cuda.is_available())'
printf 'Activate with: source %q/bin/activate\n' "$venv"
