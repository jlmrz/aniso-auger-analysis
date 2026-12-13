#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
seeds=(67108864 67108865)
if [[ "${1:-}" == "--seed" ]]; then
    if [[ ! "${2:-}" =~ ^[0-9]+$ ]]; then
        echo 'Usage: bash scripts/run_weekly_holm.sh [--seed INTEGER] [Hydra overrides...]' >&2
        exit 2
    fi
    seeds=("$2")
    shift 2
fi

for seed in "${seeds[@]}"; do
    stamp="seed-${seed}-$(date -u +%Y%m%dT%H%M%S.%NZ)"
    echo "Holm seed $seed, run_stamp=$stamp"
    .venv/bin/python -B src/point_flux_constraints.py \
        --config-name point_flux_constraints_weekly_holm \
        "isotropic_seed=$seed" "run_stamp=$stamp" "$@"
done
