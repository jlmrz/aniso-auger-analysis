#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
if [[ $# -ne 1 ]]; then
    echo "Usage: $0 OUTPUT_DIRECTORY" >&2
    exit 2
fi
mkdir -p -- "$1"
run_dir=$(cd -- "$1" && pwd)
trap 'code=$?; printf "%s\n" "$code" > "$run_dir/parallel.exit"' EXIT
exec 9>"$run_dir/parallel.lock"
flock -n 9
first="$run_dir/holm/seed-67108864"
second="$run_dir/holm/seed-67108865"
if [[ -e "$second" ]]; then
    echo "Original runner already claimed the second seed. Leaving it untouched."
    exit 75
fi

echo "Holm 67108865: GPU 1"
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -B src/point_flux_constraints.py \
    --config-name point_flux_constraints_weekly_holm \
    "isotropic_seed=67108865" "run_stamp=seed-67108865" "result_dir=$run_dir/holm" &
seed_pid=$!

# The original runner finishes seed 67108864 normally. Its next invocation
# refuses to overwrite the run directory already created by the GPU 1 worker.
while [[ ! -f "$run_dir/pipeline.exit" ]]; do
    if ! kill -0 "$seed_pid" 2>/dev/null; then
        wait "$seed_pid"
    fi
    sleep 10
done
mv "$run_dir/pipeline.exit" "$run_dir/serial.exit"
.venv/bin/python -B -c 'import json,sys; s=json.load(open(sys.argv[1])); assert s=={"exit_code":0,"check_only":False}' "$first/status.json"

echo "Minimum grid: GPU 0"
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -B src/validate_flux_crossings.py \
    --holm-run "$first" --mode minimum --out "$run_dir/grid-minimum" &
minimum_pid=$!

wait "$seed_pid"
echo "Maximum grid: GPU 1"
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -B src/validate_flux_crossings.py \
    --holm-run "$first" --mode maximum --out "$run_dir/grid-maximum" &
maximum_pid=$!

set +e
wait "$minimum_pid"
minimum_code=$?
wait "$maximum_pid"
maximum_code=$?
set -e
if ((minimum_code != 0 || maximum_code != 0)); then
    echo "Grid exit codes: minimum=$minimum_code maximum=$maximum_code"
    exit 1
fi

.venv/bin/python -B src/summarize_flux_validation.py \
    --holm-run "$first" --holm-run "$second" \
    --grid-run "$run_dir/grid-minimum" --grid-run "$run_dir/grid-maximum" \
    --out "$run_dir/report"
printf '0\n' > "$run_dir/pipeline.exit"
