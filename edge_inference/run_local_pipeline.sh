#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# 自动检测 conda 环境中的 python
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  MLC_PYTHON="${CONDA_PREFIX}/bin/python"
elif command -v python &>/dev/null; then
  MLC_PYTHON="$(command -v python)"
elif command -v python3 &>/dev/null; then
  MLC_PYTHON="$(command -v python3)"
else
  echo "[ERROR] Python not found. Please activate conda env or ensure python is in PATH." >&2
  exit 1
fi

if [[ ! -x "${MLC_PYTHON}" ]]; then
  echo "[ERROR] Python not executable: ${MLC_PYTHON}" >&2
  exit 1
fi

cd "${REPO_ROOT}"
exec "${MLC_PYTHON}" "${SCRIPT_DIR}/run_local_pipeline.py" \
  --mlc-python "${MLC_PYTHON}" \
  "$@"
