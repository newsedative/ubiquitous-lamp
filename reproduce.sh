#!/usr/bin/env bash
# Run from the repository root with the individual Parquet files in data/.
set -euo pipefail

data_dir=${1:-data}
work_dir=${2:-work}
output_dir=${3:-output}
mode=${4:-}
case "$mode" in
    ""|--extra) ;;
    *) echo "Usage: bash reproduce.sh [data] [work] [output] [--extra]" >&2; exit 2 ;;
esac
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1
unset EXTRA
mkdir -p "$work_dir" "$output_dir/recent"
cp models/cat.cbm models/lambda.txt "$output_dir/"
cp models/recent/lambda.txt "$output_dir/recent/"
g++ -O3 -std=c++17 -fopenmp src/engine.cpp -o "$work_dir/engine"
python tests/test.py "$work_dir/engine"
python tests/smoke.py "$work_dir/engine" "$output_dir"
python src/prepare.py "$data_dir" "$data_dir/history.parquet" "$work_dir" predict
python src/infer.py "$work_dir" "$output_dir" "$data_dir" 5 "$mode"
python src/check.py --data "$data_dir" --out "$output_dir" --history "$data_dir/history.parquet"
python verify.py "$output_dir" "$mode"
