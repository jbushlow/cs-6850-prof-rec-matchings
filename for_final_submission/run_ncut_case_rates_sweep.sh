#!/usr/bin/env bash
# Cluster on physical GPU 1, then compare the same saved historical directions.
# This computes cluster diagnostics; it does not rerun lambda/gamma team searches.
"""
run bash /home/jiasheng/CS6850/prof_rec_colab/run_ncut_case_rates_sweep.sh
"""

set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${SHERLOCK_PYTHON:-python}"
output_parent="${NCUT_SWEEP_OUTPUT_PARENT:-$script_dir}"
reference_run="${NCUT_REFERENCE_RUN:-${script_dir}/output_leave_one_out70_final_sweep/lambda_0_gamma_0p03}"
reference_rates="${NCUT_REFERENCE_CASE_RATES:-${script_dir}/output_leave_one_out70_final_sweep/analysis/cutoffs/case_rates.csv}"

if [[ ! -f "$reference_rates" || ! -d "$reference_run" ]]; then
    echo "Missing reference case CSV or saved evaluation run." >&2
    exit 1
fi
# Only physical GPU 1 is visible; CUDA calls inside Python use logical cuda:0.
export CUDA_VISIBLE_DEVICES=1
export NCUT_DEVICE=cuda
export NCUT_OVERWRITE=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"

for n in 40 55 85 100; do
    destination="${output_parent}/output_leave_one_out${n}_final_sweep"
    mkdir -p -- "$destination"
    (
        exec 9>"${destination}/.cluster_sweep.lock"
        if ! flock -n 9; then
            echo "Another clustering sweep owns ${destination}" >&2
            exit 1
        fi
        export NCUT_N_EIG="$n"
        export NCUT_N_CLUSTERS="$n"
        export NCUT_OUTPUT_DIR="${destination}/topic_clusters_ncut"
        echo "N_EIG=N_CLUSTERS=${n}; physical GPU 1; output ${destination}"
        if [[ -f "${NCUT_OUTPUT_DIR}/manifest.json" ]]; then
            echo "Reusing saved clustering; diagnostic step validates its model and N."
        else
            "$python_bin" -u "${script_dir}/cluster_ncut_abstracts.py" \
                2>&1 | tee -a "${destination}/clustering.log"
        fi
        "$python_bin" -u "${script_dir}/cluster_case_rates.py" \
            --clusters "$NCUT_OUTPUT_DIR" --expected-n "$n" \
            --output-dir "$destination" \
            --reference-run "$reference_run" --reference-case-rates "$reference_rates" \
            2>&1 | tee -a "${destination}/cluster_case_rates.log"
    )
done
echo "Finished all five clusterings. Each output_leave_one_out<N>_final_sweep/case_rates.csv is ready."
