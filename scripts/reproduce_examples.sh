#!/usr/bin/env bash
# Example commands. Run from anyjev-bench/; adjust paths, batch sizes and
# --n / --per-category for each benchmark.
set -e
MODEL=${MODEL:-../models/Qwen3-1.7B}
TASK=${TASK:-banking20}
OUT=${OUT:-../out}
mkdir -p "$OUT"

python run_raw_temp.py --model "$MODEL" --task "$TASK" --n 799 --temp 3.0 \
  --batch-size 64 --out "$OUT/raw_${TASK}.json"

python run_flip_temp.py --model "$MODEL" --task "$TASK" --n 799 --temp 3.0 \
  --batch-size 64 --out "$OUT/flip_${TASK}.json"

python run_temperature.py --model "$MODEL" --task "$TASK" --n 799 --tau 3.0 \
  --max-rounds 20 --batch-size 64 --out "$OUT/ijev_${TASK}.json"

python run_text_ijev.py --model "$MODEL" --task "$TASK" --n 799 --temp 3.0 \
  --max-rounds 20 --batch-size 64 --out "$OUT/ijev_text_${TASK}.json"

python run_prune_ijev.py --model "$MODEL" --task "$TASK" --n 799 \
  --init pointwise --k 5 --p 4 --tau 1e-2 --temp 3.0 --max-rounds 20 \
  --batch-size 64 --out "$OUT/prune_${TASK}.json"

python run_prune_ijev.py --model "$MODEL" --task "$TASK" --n 799 \
  --init text --k 5 --p 4 --tau 1e-2 --temp 3.0 --max-rounds 20 \
  --batch-size 64 --out "$OUT/prune_text_${TASK}.json"

python run_runoff_extra.py --model "$MODEL" --task "$TASK" --n 799 \
  --temp 3.0 --alpha 0.99 --k-min 3 --both --batch-size 64 \
  --out "$OUT/runoff_${TASK}.json"
