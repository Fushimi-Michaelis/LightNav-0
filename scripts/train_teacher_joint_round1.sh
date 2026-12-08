#!/usr/bin/env bash
# Prepare or run the fixed 4,096-decision teacher-student round.
set -euo pipefail
: "${LIGHTNAV_PYTHON:?set LIGHTNAV_PYTHON}"
: "${TEACHER_JOINT_DATA:?set TEACHER_JOINT_DATA to the full supplement output}"
: "${ROUND1_DIR:?set ROUND1_DIR to the experiment directory}"
mode=${1:?choose prepare, train, resume, or smoke}
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}

run="$ROUND1_DIR/run"
validation=422
flags=()
case "$mode" in
  prepare|train) ;;
  resume) flags+=(--resume) ;;
  smoke)
    run="$ROUND1_DIR/smoke"
    validation=8
    flags+=(--stop-after 2 --audit-updates)
    ;;
  *) echo "Unknown mode: $mode" >&2; exit 2 ;;
esac

"$LIGHTNAV_PYTHON" scripts/select_teacher_joint_round1.py \
  --data-root "$TEACHER_JOINT_DATA" --out "$ROUND1_DIR/order.json"
if [[ "$mode" == prepare ]]; then
  exit 0
fi
: "${MODEL_PATH:?set MODEL_PATH to the original LightNav-0 checkpoint}"
exec "$LIGHTNAV_PYTHON" -u scripts/train_geometry.py \
  --config configs/pose_student.yaml --model-path "$MODEL_PATH" \
  --manifest "$TEACHER_JOINT_DATA/dataset/train.jsonl" \
  --split "$TEACHER_JOINT_DATA/dataset/split.json" --pair-cache "$TEACHER_JOINT_DATA/pair_cache" \
  --output "$run" --order "$ROUND1_DIR/order.json" --seed 20261124 \
  --steps 512 --batch-size 8 --micro-batch 1 --checkpointing vision \
  --eval-samples "$validation" --warmup-steps 100 --save-every 128 "${flags[@]}"
