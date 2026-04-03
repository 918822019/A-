#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
MLC_PYTHON="/Users/wangzeyu.67/miniconda3/bin/python"

if [[ ! -x "${MLC_PYTHON}" ]]; then
  echo "[ERROR] Python not found: ${MLC_PYTHON}" >&2
  exit 1
fi

cd "${REPO_ROOT}"
exec "${MLC_PYTHON}" "${SCRIPT_DIR}/run_local_pipeline.py" \
  --mlc-python "${MLC_PYTHON}" \
  "$@"
