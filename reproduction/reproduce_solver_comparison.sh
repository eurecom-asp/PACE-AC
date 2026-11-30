#!/usr/bin/env bash
set -euo pipefail
exec "${PYTHON:-python}" "$(dirname "$0")/protocol.py" solver_comparison "$@"
