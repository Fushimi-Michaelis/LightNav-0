# Model assets and parameters

Checkpoint layout, the action decoder, `eval_config.json` and every server / CLI parameter.

## Geometry MLP and vision LoRA

`configs/geometry_mlp.yaml` trains the geometry MLP. `configs/geometry_mlp_lora.yaml`
also trains LoRA updates on the last four vision blocks. Set `vit_lora: null` or
omit that field for MLP-only training. The optional `vit_lora` mapping accepts
`rank` (8), `alpha` (16) and `num_layers` (4). Dropout is zero.

For the released 24-block checkpoint the targets are
`model.visual.blocks.{20,21,22,23}.attn.{qkv,proj}` (zero-based).
Each block uses a fused Q/K/V linear with weight shape `[3072, 1024]` and an
attention output linear with weight shape `[1024, 1024]`. The adapter computes
`W(x) + (alpha/rank) * B(A(x))` with zero-initialized B. The optimizer includes
the 132,992 geometry MLP parameters and, when enabled, 196,608 LoRA parameters.

## Offline single-GPU adapter training

Use `scripts/train_geometry.py` with `configs/geometry_mlp.yaml` for the geometry
MLP. On `lora`, `configs/geometry_mlp_lora.yaml` also enables the four vision
attention blocks. Both use a fresh copy of the base checkpoint, the same
seeded MLP initialization and the same labelled RGB manifest. The trainer
reads chronological RGB references, calibration, instruction and five tokens
from each row. SlowFast chooses the JPEGs to decode and retains absolute
frame IDs and the checkpoint's resolution and pooling.

```bash
PYTHONPATH=src .venv/bin/python scripts/train_geometry.py \
  --config configs/geometry_mlp.yaml --model-path checkpoints/LightNav-0 \
  --manifest experiments/r2r_offline_train/train.jsonl \
  --split experiments/geometry_3090/shared_split.json \
  --epochs 1 --output experiments/geometry_mlp_run01 \
  --micro-batch 1 --grad-accum 4 --checkpointing vision --patch-budget 20000
```

- `--config` selects the adapter configuration and AdamW learning rate.
  `--model-path` overrides its base checkpoint path. `--manifest` is the
  read-only JSONL index. `--output` is a new directory for checkpoint and log files.
- `--split` creates or reuses a manifest-specific list of train/validation
  indices. Reference trajectories group by scene and trajectory ID across
  instructions and poses. `--validation-fraction` defaults to `0.01` and
  `--eval-samples` defaults to a fixed seeded subset of 16 held-out rows at
  checkpoint time. Set `--eval-samples 0` to disable offline evaluation.
- Choose one of `--epochs` or `--steps` to establish the schedule.
  `--seed` defaults to `20261124`. Each epoch uses a deterministic shuffle.
  The optional `--stop-cap` limits STOP sampling in an R2R goal-location epoch.
  The default uses all STOP labels in the training partition.
- `--batch-size` sets the effective batch size and derives gradient accumulation
  from `--micro-batch`, which defaults to 1. You can also set accumulation directly
  with `--grad-accum`.
  `--patch-budget` can split a micro-batch at the sum of its original ViT
  patch rows. A single sample above the limit raises an error. `0` disables
  the limit. `--checkpointing` accepts `none`, `vision` or `all` and defaults
  to `vision`. Base weights and base compute use CUDA BF16 and SDPA. Adapters,
  optimizer moments and cross entropy use FP32. Language KV caching is disabled.
- `--warmup-steps` defaults to 100 optimizer updates followed by cosine decay
  to 10% of the learning rate in the YAML. `--save-every` defaults to 1,000
  updates. `--resume` uses the same arguments and latest completed checkpoint.
  SIGINT/SIGTERM saves at an optimizer boundary. `--stop-after` stops this
  invocation at a specified global step while retaining the original schedule.
- `--order` supplies a JSON with `manifest_sha256` and `indices` for fixed-order
  short runs using `--steps`. `--audit-updates` checks adapter and frozen tensors
  across the first two updates. `--verify-reload` checks saved validation logits
  after loading the adapter into the original model.

Teacher forcing uses apos, opos, act_l0, act_l1, act_l2, the end-of-turn token
and its trailing newline. Prefix and padding labels are `-100`. Training uses the stock full-sequence causal-LM loss. The loss is normalized
over all targets across the accumulation group. Offline evaluation projects
only the supervised causal positions onto the vocabulary. Logs include
per-channel validation accuracy, gradient norms, learning rate and CUDA peaks.
Resume state records the optimizer, scheduler, step, RNG states and initial MLP
checksum. The adapter files also work with the calibrated HF inference loader.

## Calibrated patch-ray geometry MLP (`mlp` branch)

This opt-in experiment adds a shared `Linear(6,128) -> GELU -> Linear(128,D)`
residual immediately after the HF vision `patch_embed`, before the absolute position
embedding and first ViT block. `D` comes from `vision_config.hidden_size` (1024 for the
local LightNav-0 checkpoint), so the adapter has **132,992 parameters**. The last
linear's weights and bias are zero-initialized. Original visual RoPE, absolute position
embedding, history selection, mergers/DeepStack, prompts and RVQ decoding are retained.

### Actual call chain and supported runtime

The checked environment uses **torch 2.10.0+cu126 / transformers 5.8.0**; the latter
is also pinned in `pyproject.toml`. No installed transformers files are modified.

1. `NavigationPolicy.observe` / `rgb_frame_to_model_tensor`: HWC RGB uint8 -> CHW
   float, bilinear resize with `align_corners=False`, normalize to `[-1,1]`.
2. `TrackingAgent.predict_waypoints` (or Habitat policy / HF tracking service) ->
   `VLNInferenceEngine.generate_from_frames` -> existing window/SlowFast sample builder.
3. `Qwen3VLDataProcessor.process_sample` -> `VLNQwen3VLProcessor` -> HF
   `Qwen3VLVideoProcessor`: no further resize, spatial crop, padding or frame sampling.
   An odd final frame is duplicated to complete the last temporal tubelet.
4. HF `Qwen3VLForConditionalGeneration.generate` -> inner `Qwen3VLModel.forward` ->
   `get_video_features` -> `Qwen3VLVisionModel.forward` -> `patch_embed` ->
   **geometry residual** -> absolute position embedding -> `visual.blocks[0]`.
5. `patch_embed` is `Conv3d`, kernel/stride `(2,16,16)`: input flattened pixels
   `[sum(T_grid*H_grid*W_grid),1536]`, output `[sum(...),1024]`.
6. The new differentiable training path is `build_training_sample` -> the SAME
   data processor -> `collate_training_inputs` -> `forward_training_batch` -> HF
   multimodal forward and teacher-forced causal cross entropy. Autograd follows
   the same vision call chain above.

The geometry branch supports the **HF** backend and post-ViT history pooling. Geometry with vLLM/selective tubelet caching or pre-ViT pooled
history raises an error. Existing backends remain unchanged when geometry is disabled.

### Calibration contract

`InferenceConfig.geometry_enabled` defaults to `false`.
`geometry_checkpoint` defaults to `None` (zero-initialized adapter when enabled), and
requires `geometry_enabled=True`. It points to an adapter-only checkpoint directory.

At episode reset, supply `CameraCalibration` or a dict containing:

```json
{
  "convention": "opencv_camera_to_flu_body_metres_integer_pixel_centres",
  "image_size": [270, 480],
  "K": [[400, 0, 239.5], [0, 400, 134.5], [0, 0, 1]],
  "T_body_from_cam": [[0, 0, 1, 0.1], [-1, 0, 0, 0], [0, -1, 0, 0.15], [0, 0, 0, 1]]
}
```

This JSON is an **illustrative mounting**, not measured quadruped calibration.
The explicit convention declaration is mandatory:

- Camera uses OpenCV optical axes: +x right, +y down, +z forward. Images must be
  rectified pinhole RGB; distorted fisheye/raw images need upstream rectification
  and the rectified camera's K.
- Body uses FLU: +x forward, +y left, +z up, with a fixed body-link origin.
- Translation is in **metres**. Pixel centres are indexed `(0,0)` at the first
  pixel; `image_size` is `[height,width]`, and K describes that source image.
- `p_body = R_body_from_cam @ p_cam + t_body_from_cam`. Alternatively provide
  **exactly one** `T_cam_from_body` instead; it is inverted and validated at input.
- The transform is the camera mounting relative to the body, fixed for the episode.
  It is NOT body-in-world or camera-in-world. A height measured above the ground
  must first be expressed relative to the chosen body-link origin.
- Every historical frame uses this mounting relative to its body frame at capture
  time. This branch does not transform past rays into the current body frame using
  odometry. Reset without calibration clears the previous episode's calibration;
  an enabled branch then raises on observation/forward, never substitutes identity.

For a resize from `(H,W)` to `(H',W')`, `sx=W'/W`, `sy=H'/H`:

```text
A = [[sx, 0, (sx-1)/2], [0, sy, (sy-1)/2], [0, 0, 1]]
K_new = A @ K
```

The half-pixel correction matches the actual bilinear resize, including `aspect_mode=keep`.
There is no spatial crop/padding in the current path. For a new external crop/pad,
use `calibration.transformed(A_old_to_new, new_image_size)` before passing images;
crop `(left,top)` translates pixels by `(-left,-top)`, padding by `(pad_left,pad_top)`.
If the processor unexpectedly changes spatial dimensions, geometry rejects the input.

### Ray/token alignment

A patch `(row,col)` has pixel centre:

```text
u = (col + 0.5) * patch_size - 0.5
v = (row + 0.5) * patch_size - 0.5
o = t_body_from_cam
d = normalize(R_body_from_cam @ solve(K_new, [u,v,1]))
z = patch_embedding + geometry_mlp(concat(o,d))
```

The ray rows use the **pre-merge, pre-post-pooling** grid. Order is:
`segment -> temporal_tubelet -> merge_block_row -> merge_block_col -> inner_row -> inner_col`.
For merge size 2, a block contains `(0,0),(0,1),(1,0),(1,1)` before the next block.
Rows are repeated for each tubelet, including duplicated odd final frames. Both
post-pooling and SlowFast keep `_original_video_grid_thw` authoritative. Runtime checks
require the geometry row count to equal the actual flattened pixel row count.

### Inference

Python entry point for the quadruped application (episode mounting can change at reset):

```python
from lightnav.geometry import CameraCalibration
from lightnav.tracking import build_tracking_agent

agent = build_tracking_agent(
    model_path="checkpoints/LightNav-0", backend="hf", task_key="vlnce",
    geometry_enabled=True, geometry_checkpoint="experiments/my_geometry_adapter",
)
calibration = CameraCalibration.load("camera_episode.json")
agent.reset("Walk to the door.", camera_calibration=calibration)
agent.observe(rgb_uint8_hwc)
waypoints, raw_text, latency_ms = agent.predict_waypoints(
    agent.instruction, task_type="vlnce_traj"
)
```

Direct `engine.generate_from_frames(..., camera_calibration=calibration)` and
`engine.generate(sample)` with `sample["camera_calibration"]` are also supported.
Raw sample videos must already follow the existing model-frame preprocessing contract.

`lightnav-predict` additionally exposes `--geometry_enabled`, `--geometry_checkpoint DIR`,
and `--camera_calibration JSON`:

```bash
lightnav-predict --model_path checkpoints/LightNav-0 --backend hf --task vln \
  --frames path/to/rgb_frames --instruction 'Walk to the door.' \
  --geometry_enabled --geometry_checkpoint experiments/my_geometry_adapter \
  --camera_calibration camera_episode.json
```

The stock WebSocket/Habitat launch CLIs do not yet expose geometry flags or automatically
convert simulator camera conventions. Use the calibrated Python API / `lightnav-predict`
for this experiment. Programmatic Habitat policy observations may provide
`obs["camera_calibration"]` at reset. Missing calibration is an explicit error when enabled.

### Adapter freeze and save policy

`configs/geometry_mlp.yaml` selects the HF branch, adapter-only AdamW and original
causal-LM loss. `load_training_bundle` freezes **all model parameters**, then unfreezes
`model.visual.geometry_mlp` and configured attention LoRA adapters. This includes freezing the original ViT, all mergers,
language decoder, token embeddings and LM head; any additional registered regression
head is frozen too. This released inference architecture has no separate trainable
trajectory regression head; the action codebook decoder is unchanged.

```python
from lightnav.geometry import save_geometry
from lightnav.geometry_training import (
    load_training_bundle, build_training_sample,
    prepare_training_batch, forward_training_batch,
)

bundle, optimizer = load_training_bundle("configs/geometry_mlp.yaml")
sample = build_training_sample(
    bundle, observed_rgb_history, instruction, ground_truth_five_tokens, calibration
)
batch = prepare_training_batch(bundle, sample)
optimizer.zero_grad(set_to_none=True)
loss = forward_training_batch(bundle.model, batch).loss
loss.backward()
optimizer.step()
save_geometry(bundle.model, "experiments/my_geometry_adapter")
```

`ground_truth_five_tokens` is exactly
`<apos_*><opos_*><act_l0_*><act_l1_*><act_l2_*>`. Existing assistant-only label masking
and native shifted causal-LM cross entropy are reused, including chat terminators.
No new regression or auxiliary loss is added. Training/evaluation retain autograd
through frozen layers; `eval()` alone does not disable gradients. With a zero final
linear, its gradient can be nonzero on the first backward while the first linear's
gradient is zero; after updating the final linear, the first linear can learn.

Training uses the three repeated 1D decoder position axes of the current HF
generation path. The ViT applies its existing 2D RoPE.

`save_geometry` / `load_geometry` use `geometry_mlp.safetensors` plus
`geometry_config.json`, validating width and conventions. Keep them alongside the unchanged
base checkpoint and action bundle; enable the branch explicitly when reloading the adapter.
There is no automatic detection of adapter files when the branch is disabled.

### Minimal verification

`tests/test_geometry.py` uses synthetic images/targets and tiny randomly initialized
**real HF Qwen3-VL modules**, not a mocked Transformer. Tests cover:

- exact zero-init equality of logits, loss and generated IDs;
- optical-to-body axes, known +90-degree body yaw, inverse extrinsic input;
- half-pixel resize and explicit crop/padding K updates;
- actual HF patchifier ordering across multiple frames and odd-frame duplication;
- original grids under post-ViT pooling and real SlowFast processing;
- only four MLP parameter tensors trainable, finite/nonzero final-layer gradients,
  zero first-layer gradients initially and nonzero after one optimizer step;
- frozen weights unchanged, nonzero adapter save/reload output equality;
- missing/invalid calibration errors, disabled-branch compatibility and episode reset.

An additional integration test uses the local checkpoint's real tokenizer/processor,
fabricated five-token targets and synthetic RGB history for forward/backward with
post-ViT pooling. It skips when those local processor configs are absent; it does not
download data. **None of these checks is real training or navigation performance.**

```bash
.venv/bin/python -m pytest -q tests/test_geometry.py
make test PYTHON=.venv/bin/python
make check PYTHON=.venv/bin/python
```

## Checkpoint

A Hugging Face directory (or a directory containing `hf_ckpt/`) with `config.json`,
`model*.safetensors`, `tokenizer*`, `processor_config.json`, and ideally
`eval_config.json`. The architecture must be stock `Qwen3VLForConditionalGeneration`; the
trajectory / action tokens are ordinary rows of the embedding table.

## Action decoder

An **RVQ action-tokenizer bundle**: a directory with `manifest.json`, the per-level
codebook `.npy` files and the `jacobian_weights` file it names. The released checkpoints
ship it as `action_tokenizer/`, referenced from `eval_config.json`, so it is found without
flags; `--action_tokenizer_bundle` overrides it.

## `eval_config.json` (processing parameters)

If present next to or above the checkpoint (the search walks up four parents, so
`hf_ckpt/`, the `global_step_*` directory and the run root are all covered), it supplies the
processing parameters that must match training and cannot be guessed:

```json
{
  "version": 1,
  "common": {"video_size": [224, 320], "pool_enable": true, "pool_spatial": 2,
             "pool_mode": "avg", "pool_stage": "pre_vit"},
  "tasks": {
    "trackvla": {"num_history_frames": 64, "predict_horizon": 10, "video_fps": 4,
                 "slowfast_tiers": null,
                 "action_tokenizer": {"method": "rvq", "bundle_path": "/path/to/action_tokenizer"}},
    "vlnce":    {"num_history_frames": 64, "predict_horizon": 10, "video_fps": 4,
                 "action_tokenizer": {"method": "rvq", "bundle_path": "action_tokenizer"}}
  }
}
```

| Key | Meaning |
|---|---|
| `common.video_size` | model input frame size `[H, W]`; every frame is resized to it |
| `common.pool_*` | spatial pooling of vision tokens (`pool_stage` `pre_vit` or `post_vit`) |
| `tasks.<task>.num_history_frames` | history window (frames) fed to the model per step |
| `tasks.<task>.predict_horizon` | trajectory horizon `H` (rows per chunk) |
| `tasks.<task>.video_fps` | frame rate the checkpoint was trained at (send frames at this rate or faster; waypoint rows carry no time base of their own, see [DEPLOYMENT.md](DEPLOYMENT.md)) |
| `tasks.<task>.slowfast_tiers` | optional multi-rate history layout (SlowFast checkpoints keep the whole episode) |
| `tasks.<task>.action_tokenizer` | decoder snapshot: `{"method": "rvq", "bundle_path"}`; relative paths resolve against the config's directory |

`tasks` is keyed by task: `trackvla` for tracking (`--task tracking`), `vlnce` for
navigation (`--task vln`, and the Habitat evaluation). Values are read automatically; the CLIs'
`--num_history_frames` (and `--pool_spatial`, where offered) override them. Without the file the code
falls back to conservative defaults (`num_history_frames=16`, no pooling,
`video_size=(224, 320)`) which will not match a trained checkpoint — treat a missing
`eval_config.json` as a warning sign. Full schema: `src/lightnav/eval_config.py`.


### Shipping the action decoder with the checkpoint

`tasks.<task>.action_tokenizer.bundle_path` may be a **relative path**; it is resolved
against the directory holding `eval_config.json` (falling back to the checkpoint
directory). The released checkpoints ship their decoder this way:

```
hf_ckpt/
  config.json, model-*.safetensors, tokenizer*, processor_config.json
  eval_config.json          # bundle_path: "action_tokenizer" (both tasks)
  action_tokenizer/         # manifest.json + codebook_l*.npy + jacobian_weights.npy (+ alpha)
```

With such a layout `lightnav-serve`, `lightnav-predict`, `lightnav-eval-habitat` and
`build_tracking_agent()` need no `--action_tokenizer_bundle`: the
decoder is taken from the task entry that matches the server task (`--task tracking` →
`trackvla`, `--task vln` → `vlnce`), then from the other tasks, then from the sibling
directories `action_tokenizer/<task>` or `action_tokenizer/`. The explicit flag always
wins.

## Server / CLI parameters

`lightnav-serve` flags (environment names are what `scripts/start_servers.sh` and
`docker/entrypoint.sh` read):

| Flag | Env | Default | Meaning |
| --- | --- | --- | --- |
| `--model_path` | `MODEL_PATH` | required | checkpoint directory |
| `--action_tokenizer_bundle` | `ACTION_TOKENIZER_BUNDLE` | from the checkpoint | RVQ bundle dir; overrides the decoder the checkpoint ships |
| `--task` | `TASK` | `tracking` | `tracking` (tracking prompt, `tasks.trackvla`) or `vln` (VLN prompt, `tasks.vlnce`) |
| `--backend` | `BACKEND` | `vllm_local` | `vllm_local` or `hf` |
| `--gpu_memory_utilization` | `GPU_MEM_UTIL` | `0.85` | fraction of GPU memory handed to the vLLM engine |
| `--max_batch_size` | `MAX_BATCH_SIZE` | `8` | max sessions per scheduler tick; also sizes vLLM `max_num_seqs`. `1` = strictly serial |
| `--max_wait_ms` | `MAX_WAIT_MS` | `8` | max wait to fill a batch; a lone request is flushed after 2 ms |
| `--quantization` | `VLLM_QUANT` | none (bf16) | `fp8_llm_only`: fp8 LLM, bf16 ViT (~1.5× on Jetson Thor). On SM 11.0 also set `VLLM_DISABLED_KERNELS`; `scripts/serve_thor.sh` does both. See [JETSON_THOR.md](JETSON_THOR.md) |
| `--vit_cache_entries` | `VLN_VIT_CACHE_ENTRIES` | auto (512 w/ SlowFast) | ViT tubelet LRU capacity (`vllm_local`; speed only, never output). Long robot sessions want `1024` |
| `--num_history_frames` | `NUM_HISTORY_FRAMES` | checkpoint config | history-window override (normally leave unset) |
| `--pool_spatial` | `POOL_SPATIAL` | checkpoint config | spatial-pooling override |
| `--aspect_mode` | `ASPECT_MODE` | `stretch` | `stretch`: resize every frame to `video_size` (training behaviour); `keep`: per-session size with the camera's aspect ratio at the same pixel budget (4:3 → 288×384 for a 256×448 checkpoint) |
| `--max_new_tokens` | `MAX_NEW_TOKENS` | `8` | lower bound for the per-step decode cap (see below) |
| `--host` / `--port` | `HOST` / `PORT` | `0.0.0.0` / `8050` | bind address |
| `--ready_file` | – | none | file touched once the port is bound (used by the launchers) |
| `--no_warmup` | – | off | skip the synthetic warm-up inference before binding the port |
| `--record_dir` | `RECORD_DIR` | off | record every connection's episodes (frames + per-step records) for `lightnav-render` (see [DEPLOYMENT.md](DEPLOYMENT.md)) |
| `--record_fps`, `--record_timeline`, `--no_record_images` | `RECORD_FPS`, `RECORD_TIMELINE`, `RECORD_IMAGES` | `10`, `realtime`, images on | recording defaults written to the manifest / frame storage |
| `--cam_hfov_deg`, `--cam_height`, `--traj_forward_offset`, `--waypoint_dt_s` | `CAM_HFOV_DEG`, `CAM_HEIGHT`, `TRAJ_FORWARD_OFFSET`, `WAYPOINT_DT_S` | `90`, `0.5`, auto, `0.1` | client-camera geometry and HUD convention used only by the rendered overlay |

### MuJoCo demo parameters

`mujoco_demo` is a separate `uv` project. Run `./run.sh` for its bundled
TurtleBot, or use `uv run --extra microduck vln-mujoco ...` when selecting the
optional MicroDuck backend. MicroDuck needs two external files, the MJCF from
`pollen-robotics/microduck_rl` and an ONNX policy from
`pollen-robotics/microduck-policies`; the download steps are in
[mujoco_demo/README.md](../mujoco_demo/README.md#microduck-optional).

| Flag | Default | Meaning |
| --- | --- | --- |
| `--host` / `--port` | `127.0.0.1` / `8088` | web-console bind address |
| `--vln-server` | empty | default LightNav WebSocket URL shown in the console |
| `--robot` | `turtlebot` | robot backend: `turtlebot` or `microduck` |
| `--robot-model` | none | external MicroDuck MJCF; required only with `--robot microduck` |
| `--walking-policy` | none | external MicroDuck ONNX policy; required only with `--robot microduck` |

Engine-level environment variables (no flag):

| Variable | Default | Meaning |
| --- | --- | --- |
| `VLN_KV_CACHE_GIB` | auto | vLLM KV-cache size in GiB (auto-scales with `max_num_seqs`, floor 2 GiB) |
| `VLN_VLLM_ENFORCE_EAGER` | `0` | `1` disables CUDA-graph capture (faster start, slower steps) |
| `LIGHTNAV_ATTN` | `sdpa` | attention implementation for the `hf` backend (e.g. `flash_attention_2`) |
| `VLN_EVAL_TEMPERATURE` / `TOP_P` / `TOP_K` | greedy | sampling knobs for experiments; benchmark numbers assume they are unset |

**Decode token budget.** A step emits a *grounding prefix* followed by the action token(s):
one `<act_l{d}_*>` per RVQ level. The server
probes the tokenizer for the grounding families it knows and caps generation at
`max(--max_new_tokens, prefix + action_tokens)`, which saves the decode step otherwise spent
reaching `eos` without ever truncating the action.

| checkpoint family | grounding prefix | tokens |
|---|---|---|
| tracking, legacy | `<tpos_k>` | 1 |
| tracking + grid pointing | `<opos_k>` | 1 |
| navigation + dual pointing | `<apos_A><opos_O>` | 2 |

**GPU sizing.** The 4B checkpoint needs ~10 GB for weights in bf16 plus the vLLM KV cache;
one 24 GB GPU comfortably serves one engine with `--gpu_memory_utilization 0.85`. When
several servers share a GPU, `scripts/start_servers.sh` divides the utilisation by
`SERVERS_PER_GPU`.

Note what `--gpu_memory_utilization` does *not* do here. The engine passes an explicit
`kv_cache_memory_bytes` (`VLN_KV_CACHE_GIB`, floor 2 GiB) and therefore skips vLLM's
profile run, so real usage is roughly weights + that KV cache + CUDA graphs (~15 GB for
the released 4B checkpoint) whatever the fraction says. The fraction still acts as the
ceiling vLLM checks against free memory at start-up, so lower it when the GPU is shared
with another job, and raise `VLN_KV_CACHE_GIB` — not the fraction — when you want a
bigger KV cache.

---

## Input aspect ratio (`--aspect_mode`)

The checkpoints are trained on frames resized to a fixed `common.video_size` (256×448 for
the released checkpoint, ≈16:9). By default (`stretch`) every client frame is resized to
that size regardless of its aspect ratio, exactly as in training — a 4:3 camera therefore
arrives horizontally squeezed.

`--aspect_mode keep` (env `ASPECT_MODE=keep`; also `lightnav-predict --aspect_mode`,
`lightnav-eval-habitat --aspect_mode`, `build_tracking_agent(aspect_mode=)`) instead picks,
per session from its first frame, the size with the **source aspect ratio** whose area is
closest to `video_size` and whose sides are multiples of 32 (patch × merge; and of the pre-ViT
pooling factors when the checkpoint pools before the ViT). The vision-token count per frame
stays at the training budget, so history length and sequence length are unchanged:

| camera | `stretch` | `keep` |
|---|---|---|
| 16:9 (480×270, 1920×1080) | 256×448 | 256×448 (identical) |
| 4:3 (640×480) | 256×448 (squeezed) | 288×384 |
| 1:1 | 256×448 | 352×352 |

Frames within one session must share one size (the first frame decides; `reset` starts
over). `keep` avoids geometric distortion but changes the token grid the model sees, which
the released checkpoint was not trained on — validate on your robot before relying on it.
Full native resolution (feeding the camera's own pixel count) is not supported.

### Reference-camera visual RoPE

The optional `model.pose_rope: true` requires `model.pose_rope_reference` with
an OpenCV-to-body calibration JSON. `configs/pose_rope_reference.json` records
R2R's standard 480×270, 120° horizontal-FOV, 0.88 m mount. The processor
projects calibrated patch rays into the reference using rotation only. It
resizes the reference intrinsics per original visual grid and uses floating
patch-centre coordinates in Qwen's merge-block order. Rays behind the reference
or outside its patch-centre lattice keep their native position.

A zero-initialized FP32 scalar scales the projected offset in every visual
attention block. Qwen applies the resulting continuous phases to Q and K. The
original absolute position embeddings, image order, merger, post-ViT pooling,
and language positions are kept. Each step logs the scalar, its gradient norm,
and the fraction of visual rows that fell back. A trained adapter records the
reference and scalar in its checkpoint. HF inference restores the branch with
`geometry_enabled` and `geometry_checkpoint`, plus ordinary per-episode camera
calibration.

### Four-arm pose and vision-distillation experiment

Use `scripts/prepare_pose_pairs.py` in Habitat Python with
`PYTHONPATH=src:habitat_server`. `--archive` is the existing full R2R offline
archive, `--split` is the recorded trajectory-disjoint split and `--out` is a
new directory. `--train`, `--validation`, `--min-history`, `--max-history`,
`--max-scene-mib`, `--seed` and repeated `--include-index` control the fixed
selection. `--habitat-config` must match the archive. `--reference` defaults to
`configs/pose_rope_reference.json`. The archived joint RGB is byte-checked
against the rendered current frame. The standard RGB is saved as a lossless
image. Raw simulator optical-axis depth is used in metres. The output contains
continuous standard patch coordinates, native patch row IDs and masks. Depth
edges, invalid depth, occlusions and out-of-range projections are excluded.
The paired set keeps the existing train/validation trajectory partition.

`scripts/cache_pose_teacher.py --pairs DIR --manifest TRAIN --model-path BASE
--out DIR` runs the original visual tower in eval with no gradients and no
adapters. `--prototypes` defaults to 128, `--prototype-samples` to 32768,
`--temperature` to 0.1, `--seed` to 20261201, `--device` to CUDA BF16 and
`--cpu-threads` to 8. The teacher uses the standard current tubelet, composed
of the recorded predecessor and current frame. The match uses current-frame
depth. Teacher features are bilinearly sampled before the merger. The cache
contains FP16 cosine logits and fixed spherical k-means centres fitted from
training trajectories. FP32 KL uses the same temperature recorded in the cache.
The cache records the teacher checkpoint, processor, prototype and pair hashes.

`scripts/train_pose_ablation.sh` takes `baseline`, `rope`, `kl` or `both`.
It uses `LIGHTNAV_PYTHON`, `MODEL_PATH`, `TRAIN_MANIFEST`, `TRAIN_SPLIT`,
`PAIR_DIR`, `STEPS` and `TRAIN_OUTPUT`; `PAIR_CACHE` is required for the two KL
arms. All arms use the same order and the same fresh MLP + ViT LoRA. In the
train CLI, `--pose-rope` and `--vision-distill` independently enable the two
objectives. `--pose-rope-reference` selects the standard calibration. For KL,
`--pair-cache` must cover the selected order. `--vision-temperature`,
`--vision-weight`, and `--vision-warmup` default to 0.1, 0.1, and 100 updates.
KL is normalized by the number of valid matches across the optimizer step.
The nav CE retains all RGB history and all targets, including on samples with
zero matches. `--audit-vision-kl` checks one real-batch visual-only backward.
`--device cpu --cpu-threads N` uses FP32 for functional validation. The default
student configuration is CUDA BF16. `--resume` and `--verify-reload` use the
same arguments as before. Logs record nav CE, unweighted and weighted KL,
match count, teacher entropy and grouped gradients.

For closed-loop R2R evaluation, `scripts/eval_pose_adapter.sh` consumes the
original experiment through `EVAL_MANIFEST_DIR` and sets the fixed test seeds.
Set `CONDITION=baseline` or `CONDITION=joint` and choose a fresh `OUTPUT_ROOT`.
Set `MODEL_PATH`, `DATA_PATH`, `SCENES_DIR`, `HABITAT_PYTHON`, and `CLIENT_PYTHON`.
Set `GEOMETRY_CHECKPOINT` to the actual adapter directory. The Habitat client
passes fixed mounting calibration from reset observations to the HF engine.
The adapter contains the learned RoPE scalar and reference. Base-model runs can
omit `GEOMETRY_CHECKPOINT` to evaluate the original checkpoint on the same
frozen episode and camera manifests.

### Unified pose student

Use `configs/pose_student.yaml` with `scripts/train_geometry.py` and the existing
`--pair-cache` to enable the ray MLP, reference-camera vision RoPE, vision LoRA,
and patch KL in one run. The base weights remain frozen. Use
`--no-vision-distill` to override KL in this configuration.
This configuration defaults to LoRA rank 32 and an effective batch size of 8
with one sample per micro-batch and eight gradient accumulation steps.
Set `--batch-size` to override the effective batch size in the YAML.

### Standard-camera R2R teacher rollouts

Run `PYTHONPATH=src python scripts/collect_r2r_teacher.py --help` for the
collector options. The model path should point to the original LightNav-0
checkpoint, including its evaluation configuration and action tokenizer.
`--archive` identifies the frozen offline archive with `source.json` and
`pose_manifest.jsonl`. The collector verifies the train split and manifest
checksums and joins by scene and episode. It uses the original evaluation loop,
standard camera, BF16 HF generation and Habitat R2R success measure with a
3 m geodesic radius. Use `--all` for the complete split. The default pilot
selects five episodes from distinct scenes when possible, one per start
geodesic length quintile. Up to five preselected supplementary episodes run
only when none of the primary episodes succeeds.

`selection.json` freezes the inventory and settings. Repeat the same command
with `--resume` to skip committed episode shards. An incomplete shard from an
interruption is collected again. `episode_stats.jsonl` includes every published
episode. `teacher_index.jsonl` contains valid decisions from successful
episodes, including valid teacher STOP decisions. Complete raw generation and
controller records remain in each shard's `decisions.jsonl`. Each
`teacher_tokens_std` entry contains its actual generated vocabulary ID, token
string, channel code and position in `raw_generation_ids`. Write derived
joint-view targets to separate fields or files.

`frames.jsonl` stores Habitat body positions in world metres, XYZW
quaternions and RGB digests. Decision history segments reference these frames
in the exact SlowFast order. Each frame uses the shard's standard OpenCV camera
to FLU body calibration, with camera intrinsics using integer pixel centres.
Regular grid tokens also retain their decoded pixel centres and raw aligned
optical-axis depth in metres when valid. The resulting camera-space 3D points
are estimates. Successful shards preserve one lossless RGB probe. To regenerate
dense RGBD for any frame, use the Habitat interpreter with
`PYTHONPATH=habitat_server python scripts/replay_r2r_teacher_frame.py --help`.
The replay checks the stored RGB digest and saves unnormalized optical-axis
depth as a NumPy array.

For one episode per expert trajectory, first run
`PYTHONPATH=src python -m lightnav.habitat.r2r_teacher_selection select`
with `--train /path/to/train.json.gz --out /path/to/manifest.json`. The command
groups by original scene and trajectory ID, sorts groups and their numeric
episode IDs, then draws one episode per group using seed `20261125`. Running
it again verifies and reuses the exact manifest. Use collector
`--trajectory-manifest /path/to/manifest.json --resume` in a separate output
directory. For a limited acceptance run, repeat `--episode-id` for the desired
manifest IDs. The full plan is recorded even on a limited invocation. Remove
the `--episode-id` filters to resume across the entire manifest. Each selected
episode is checked against the observed original instruction, and a failed
rollout leaves the other instructions on its trajectory untouched.
Use `PYTHONPATH=src python -m lightnav.habitat.r2r_teacher_selection status --out /path/to/run`
to read published episode counts and estimate remaining time from the mean
elapsed time of all completed episodes, including failures.

### Joint-view supervision from teacher rollouts

Run `scripts/render_teacher_joint.py` with the Habitat interpreter and
`PYTHONPATH=src:habitat_server`. Pass the rollout directory via `--run`, a
separate directory via `--out`, and repeat `--episode-id` for each published
successful rollout to replay. Repeating the command verifies and skips already
published derived episodes. Add `--save-depth` to retain the raw RGB-aligned
optical-axis depth maps for inspection.
Use `--all-successful` in place of explicit episode IDs to replay every success
from a completed full rollout once `episode_stats.jsonl` covers its entire plan.

The replay checks the recorded body poses, standard RGB hashes and decision
point depths. It reuses each episode's frozen camera mount to render joint RGB
and stores patch matches and both views' token records in the derived episode.
Action tokens keep their original IDs. Point tokens are derived in the joint
camera frame. A standard `<opos_0>` without a 3D point leaves the joint target
unknown. The episode shard preserves every valid teacher decision.

Run `scripts/build_teacher_joint.py` with the LightNav interpreter and
`PYTHONPATH=src`, using the same `--run` and passing the render output as
`--root`. This freezes `dataset/train.jsonl` and `dataset/split.json` for the
complete five-token examples. Cache construction fits shared prototypes from
the training split and streams the standard-camera ViT outputs into
`pair_cache/`. Rerunning verifies and skips completed cache shards. Start a
separate derived output directory when expanding a frozen dataset snapshot.
Use the generated manifest, split, and `--pair-cache` with
`scripts/train_geometry.py` and `configs/pose_student.yaml`.

### First training round for the joint-view student

Set `LIGHTNAV_PYTHON`, `MODEL_PATH`, `TEACHER_JOINT_DATA`, and `ROUND1_DIR` before
running `bash scripts/train_teacher_joint_round1.sh prepare`. This freezes a
4,096-decision order across 900 trajectories, covering every scene in the
training split and matching the source STOP fraction. The order records the
source manifest, split and cache hashes. `train` runs 512 updates at effective
batch size 8 and saves checkpoints every 128 steps. `resume` restores the
latest complete checkpoint. `smoke` runs two steps in a separate directory.
Validation reports per-token accuracy and the fraction of decisions in which
all three action token predictions match their targets under teacher forcing.

### Full teacher-supervised training

Set `LIGHTNAV_PYTHON`, `MODEL_PATH`, `TEACHER_JOINT_DATA`, `FULL_TRAIN_DIR`, and
`PARENT_ADAPTER` before running `bash scripts/train_teacher_joint_full.sh train`.
Set `PARENT_ADAPTER` to the completed first-round checkpoint. The command
loads its ray MLP, ViT LoRA, and Pose RoPE weights, creates a fresh optimizer
and learning-rate schedule, and records the parent adapter checksums. It
shuffles all training rows for one epoch with effective batch size 8, a peak
learning rate of `5e-5`, and the existing navigation CE and visual KL losses.
Checkpoints and validation on the frozen split are written every 1,000 steps
and at the end of the epoch.

Use `resume` with the same full experiment directory to restore its optimizer,
schedule, and sample order. The new run's checkpoints carry all adapter
weights required for resume. Use `smoke` to exercise the same full dataset
entry point for two steps in a separate directory.
