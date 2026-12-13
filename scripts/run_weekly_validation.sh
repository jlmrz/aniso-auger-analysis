#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
export CUDA_VISIBLE_DEVICES=0
if [[ $# -ne 1 ]]; then
    echo "Usage: $0 OUTPUT_DIRECTORY" >&2
    exit 2
fi
mkdir -p -- "$1"
run_dir=$(cd -- "$1" && pwd)
trap 'code=$?; printf "%s\n" "$code" > "$run_dir/pipeline.exit"' EXIT
exec 9>results/weekly-validation/full-gpu0.lock
flock -n 9
mkdir -p "$run_dir/holm"
for seed in 67108864 67108865; do
    echo "Holm: $seed"
    .venv/bin/python -B src/point_flux_constraints.py \
        --config-name point_flux_constraints_weekly_holm \
        "isotropic_seed=$seed" "run_stamp=seed-$seed" "result_dir=$run_dir/holm"
done
holm="$run_dir/holm/seed-67108864"
for mode in minimum maximum; do
    echo "Crossing grid: $mode"
    .venv/bin/python -B src/validate_flux_crossings.py \
        --holm-run "$holm" --mode "$mode" --out "$run_dir/grid-$mode"
done
.venv/bin/python -B src/summarize_flux_validation.py \
    --holm-run "$holm" --holm-run "$run_dir/holm/seed-67108865" \
    --grid-run "$run_dir/grid-minimum" --grid-run "$run_dir/grid-maximum" \
    --out "$run_dir/report"
