#!/usr/bin/env bash
# End-to-end check of the whole pipeline on a tiny fake dataset (CPU, ~1-2 min).
# It only proves the code runs; the numbers it prints are meaningless.
set -euo pipefail
cd "$(dirname "$0")/.."
TMP=$(mktemp -d)
python tests/make_fake_food101.py "$TMP/raw"
python scripts/prepare_data.py --source local --raw-root "$TMP/raw" --out "$TMP/food20" --workers 2
for cfg in scratch_cnn resnet50 resnet50_scratch; do
  python scripts/train.py --config configs/$cfg.yaml --data-dir "$TMP/food20" \
    --runs-dir "$TMP/runs" --epochs 2 --num-workers 0 --max-batches 3 --no-pretrained \
    --device cpu
  python scripts/evaluate.py --run "$TMP/runs/$cfg" --data-dir "$TMP/food20" \
    --num-workers 0 --device cpu
done
python scripts/compare.py --runs "$TMP/runs/scratch_cnn" "$TMP/runs/resnet50" "$TMP/runs/resnet50_scratch" --out "$TMP/results"
echo "Smoke test passed. Outputs in $TMP"
