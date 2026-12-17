#!/usr/bin/env bash
# Inference only. Run analyze_sherlocking_temporal.py separately afterward.
# Usage: bash prof_rec_colab/run_sherlocking_temporal.sh [runner arguments]
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
exec "${SHERLOCK_PYTHON:-python}" -u "${script_dir}/run_sherlocking_temporal.py" "$@"
