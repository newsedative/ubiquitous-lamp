#!/usr/bin/env bash
# Launch from the unpacked project root on Linux x86-64.
set -euo pipefail
stage=${1:-predict}
data=${2:-data}
work=${3:-work}
out=${4:-output}
threads=${THREADS:-5}
history=${HISTORY:-$data/history.parquet}
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1
unset EXTRA
mkdir -p "$work" "$out"
g++ -O3 -std=c++17 -fopenmp src/engine.cpp -o "$work/engine"
python tests/test.py "$work/engine"
python src/prepare.py "$data" "$history" "$work" "$stage"
make_days(){
    local first=$1 last=$2 log="$work/window$1.log"
    : > "$log"
    "$work/engine" "$work" "$first" "$last" "$threads" 140 2>"$log" &
    local pid=$!
    for ((d=first;d<=last;d++)); do
        while ! grep -q "^done $d " "$log"; do
            if ! kill -0 "$pid" 2>/dev/null; then
                wait "$pid"
                grep -q "^done $d " "$log" || { cat "$log"; exit 1; }
            fi
            sleep 1
        done
        python src/compact.py "$work" "$d"
        if ((d < -3)); then rm "$work/$d.rows"; fi
    done
    wait "$pid"
}
if [[ "$stage" == all ]]; then
    make_days -7 -1
    make_days -12 -8
    for job in 'short -7' 'long -12'; do
        read -r tag start <<<"$job"
        python src/model.py "$work" "$out/$tag" "$start" -4 rank "$threads"
        python src/model.py "$work" "$out/$tag" "$start" -4 cat 4
        python src/model.py "$work" "$out/$tag" "$start" -4 eval "$threads"
    done
    python src/evaluation.py "$out" short long
    VALIDATION_MODELS="$out" python src/diagnose.py "$work" short long
    python src/interest.py "$work" "$out/long" labels
    python src/interest.py "$work" "$out/long" -4 3
    python src/blend.py "$work" "$out/long" 3
    python src/stability.py "$work" "$out"
    python src/validate.py "$work" "$out"
    python src/uncertainty.py "$out"
    for d in -3 -2 -1; do rm "$out/details$d.npy" "$out/long/pred$d.npy"; done
    python src/model.py "$work" "$out/recent" -4 -1 rank 3
    python src/model.py "$work" "$out" -12 -1 rank "$threads"
    python src/model.py "$work" "$out" -12 -1 cat 4
elif [[ "$stage" == predict ]]; then
    cp models/cat.cbm models/lambda.txt "$out/"
    mkdir -p "$out/recent"
    cp models/recent/lambda.txt "$out/recent/"
else
    echo "Expected predict or all" >&2
    exit 1
fi
python src/importance.py "$out"
python tests/smoke.py "$work/engine" "$out"
python src/infer.py "$work" "$out" "$data" "$threads" "${5:-}"
python src/check.py --data "$data" --out "$out" --history "$history"
python src/coverage.py "$out" "$data" "$history"
