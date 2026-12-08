#!/usr/bin/env bash
# Train the joint-view student for one pass over the full teacher dataset.
set -euo pipefail
: "${LIGHTNAV_PYTHON:?set LIGHTNAV_PYTHON}"
: "${MODEL_PATH:?set MODEL_PATH to the original LightNav-0 checkpoint}"
: "${TEACHER_JOINT_DATA:?set TEACHER_JOINT_DATA to the full supplement output}"
: "${FULL_TRAIN_DIR:?set FULL_TRAIN_DIR to the experiment directory}"
mode=${1:?choose train, resume, or smoke}
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}

run="$FULL_TRAIN_DIR/run"
validation=422
flags=()
case "$mode" in
  train) flags+=(--init-adapter "${PARENT_ADAPTER:?set PARENT_ADAPTER to the first-round checkpoint}") ;;
  resume) flags+=(--resume) ;;
  smoke)
    run="$FULL_TRAIN_DIR/smoke"
    validation=8
    flags+=(--init-adapter "${PARENT_ADAPTER:?set PARENT_ADAPTER to the first-round checkpoint}"
            --stop-after 2 --audit-updates)
    ;;
  *) echo "Unknown mode: $mode" >&2; exit 2 ;;
esac

exec "$LIGHTNAV_PYTHON" -u scripts/train_geometry.py \
  --config configs/pose_student.yaml --model-path "$MODEL_PATH" \
  --manifest "$TEACHER_JOINT_DATA/dataset/train.jsonl" \
  --split "$TEACHER_JOINT_DATA/dataset/split.json" --pair-cache "$TEACHER_JOINT_DATA/pair_cache" \
  --output "$run" --epochs 1 --seed 20261124 \
  --batch-size 8 --micro-batch 1 --checkpointing vision --learning-rate 5e-5 \
  --eval-samples "$validation" --warmup-steps 100 --save-every 1000 "${flags[@]}"
