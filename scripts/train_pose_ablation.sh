#!/usr/bin/env bash
# Run one arm on precisely the same paired order; the checkpoint records all overrides.
set -euo pipefail
: "${LIGHTNAV_PYTHON:?set LIGHTNAV_PYTHON}"
: "${MODEL_PATH:?set the original LightNav-0 checkpoint}"
: "${TRAIN_MANIFEST:?set the frozen R2R train.jsonl}"
: "${TRAIN_SPLIT:?set the trajectory-disjoint split JSON}"
: "${PAIR_DIR:?set the paired data directory}"
: "${TRAIN_OUTPUT:?set the output for this arm}"
: "${STEPS:?set the shared number of optimizer updates}"
root=$(cd "$(dirname "$0")/.." && pwd)
mode=${1:?choose baseline, rope, kl, or both}
shift
flags=()
case "$mode" in
  baseline) ;;
  rope) flags+=(--pose-rope) ;;
  kl) flags+=(--vision-distill --pair-cache "${PAIR_CACHE:?set PAIR_CACHE}") ;;
  both) flags+=(--pose-rope --vision-distill --pair-cache "${PAIR_CACHE:?set PAIR_CACHE}") ;;
  *) echo "Unknown arm: $mode" >&2; exit 2;;
esac
cd "$root"
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
exec "$LIGHTNAV_PYTHON" -u scripts/train_geometry.py \
  --config configs/geometry_mlp_lora.yaml --model-path "$MODEL_PATH" \
  --manifest "$TRAIN_MANIFEST" --split "$TRAIN_SPLIT" --output "$TRAIN_OUTPUT" \
  --order "$PAIR_DIR/order.json" --steps "$STEPS" --seed 20261124 \
  --micro-batch 1 --grad-accum 4 --checkpointing vision --patch-budget 20000 \
  --warmup-steps 100 --save-every 250 "${flags[@]}" "$@"
