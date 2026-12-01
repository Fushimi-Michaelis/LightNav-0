#!/usr/bin/env bash
# Closed-loop comparison on an existing paired R2R benchmark manifest.
set -euo pipefail
: "${EVAL_MANIFEST_DIR:?set EVAL_MANIFEST_DIR to the original R2R experiment directory}"
: "${OUTPUT_ROOT:?set a fresh OUTPUT_ROOT}"
: "${MODEL_PATH:?set the original LightNav-0 checkpoint}"
: "${DATA_PATH:?set the R2R data root}"
: "${SCENES_DIR:?set the MP3D scenes root}"
: "${HABITAT_PYTHON:?set the Habitat Python path}"
: "${CLIENT_PYTHON:?set the LightNav Python path}"
[[ ! -e "$OUTPUT_ROOT" ]] || { echo "Output already exists: $OUTPUT_ROOT" >&2; exit 1; }
root=$(cd "$(dirname "$0")/.." && pwd)
case "${CONDITION:-joint}" in
  baseline|joint) ;;
  *) echo "CONDITION must be baseline or joint" >&2; exit 2;;
esac
export TASK=vlnce BACKEND=hf SPLIT=val_unseen GPU_IDS=0 EPISODES=-1 MAX_STEPS=500
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LIGHTNAV_ATTN=sdpa
export SUCCESS_DISTANCE=3.0 MODEL_SEED=20261114 SIM_SEED=20261114 CAMERA_SAMPLE_ID=0
export CAMERA_MANIFEST="$EVAL_MANIFEST_DIR/camera_samples.jsonl"
export EPISODE_MANIFEST="$EVAL_MANIFEST_DIR/episodes.json"
export CAMERA_CONDITION="${CONDITION:-joint}"
[[ -f "$CAMERA_MANIFEST" && -f "$EPISODE_MANIFEST" ]] || exit 2
exec bash "$root/scripts/eval_habitat.sh"
