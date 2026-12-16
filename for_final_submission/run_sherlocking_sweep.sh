#!/usr/bin/env bash
# Fifteen settings, four concurrent papers per setting, one shared cache.
# Usage: bash prof_rec_colab/run_sherlocking_sweep.sh
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
sweep_root="${SHERLOCK_SWEEP_DIR:-${script_dir}/output_leave_one_out70_final_sweep}"
python_bin="${SHERLOCK_PYTHON:-python}"
mkdir -p -- "$sweep_root"
sweep_root="$(cd -- "$sweep_root" && pwd)"

export SHERLOCK_DEVICE="${SHERLOCK_DEVICE:-cuda:1}"
export SHERLOCK_CASE_WORKERS="${SHERLOCK_CASE_WORKERS:-4}"
# Preserve the script's current generation batch unless explicitly overridden.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"

# Prevent two sweep launchers from scheduling the same output directories.
exec 9>"${sweep_root}/.sweep.lock"
if ! flock -n 9; then
    echo "Another sweep is already using ${sweep_root}" >&2
    exit 1
fi

run_setting() {
    local lambda_value="$1"
    local gamma_value="$2"
    local destination="${sweep_root}/lambda_${lambda_value//./p}_gamma_${gamma_value//./p}"
    mkdir -p -- "$destination"
    echo "Starting lambda=${lambda_value}, gamma=${gamma_value}; ${SHERLOCK_CASE_WORKERS} concurrent papers"
    SHERLOCK_LAMBDA="$lambda_value" SHERLOCK_GAMMA="$gamma_value" \
        SHERLOCK_OUTPUT_DIR="$destination" \
        "$python_bin" -u "${script_dir}/sherlocking_leave_one_out_final.py" \
        2>&1 | tee -a "${destination}/run.log"
    "$python_bin" "${script_dir}/sherlocking_leave_one_out_final.py" \
        --summarize-sweep "$sweep_root"
}

# Resume/reuse the existing baseline first; do not copy its completed results.
run_setting 0.25 0.05
for lambda_value in 0 0.1 0.25 0.4 0.55; do
    for gamma_value in 0.03 0.05 0.07; do
        if [[ "$lambda_value" == 0.25 && "$gamma_value" == 0.05 ]]; then
            continue
        fi
        run_setting "$lambda_value" "$gamma_value"
    done
done
echo "Finished all 15 settings. Summary: ${sweep_root}/sweep_summary.csv"
