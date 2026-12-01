"""Synthetic CPU verification, using REAL transformers blocks (no pretrained weights).

These are wiring/gradient tests, not navigation training or robustness results.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lightnav.geometry import (
    CONVENTION,
    CameraCalibration,
    enable_geometry,
    freeze_for_geometry_training,
    geometry_context,
    geometry_for_sample,
    load_geometry,
    patch_rays,
    save_geometry,
)
from lightnav.geometry_training import forward_training_batch


def calibration(image_size=(64, 64), rotation=None):
    # OpenCV optical -> FLU: camera forward becomes body forward.
    r = torch.tensor([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]], dtype=torch.float64)
    if rotation is not None:
        r = torch.as_tensor(rotation, dtype=r.dtype) @ r
    t = torch.eye(4, dtype=torch.float64)
    t[:3, :3] = r
    t[:3, 3] = torch.tensor([.1, -.2, .3])
    h, w = image_size
    return CameraCalibration([[80., 0., (w - 1) / 2], [0., 80., (h - 1) / 2], [0., 0., 1.]],
                             t, image_size)


@pytest.fixture
def tiny_model():
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    torch.manual_seed(9)
    config = Qwen3VLConfig(
        text_config=dict(vocab_size=128, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         head_dim=8),
        vision_config=dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=4,
                           out_hidden_size=32, num_position_embeddings=16, patch_size=16,
                           temporal_patch_size=2, spatial_merge_size=2,
                           deepstack_visual_indexes=[0]),
        image_token_id=100, video_token_id=101, vision_start_token_id=102,
        vision_end_token_id=103, eos_token_id=2, pad_token_id=0,
    )
    config._attn_implementation = "sdpa"
    return Qwen3VLForConditionalGeneration(config).eval()


def synthetic_batch():
    # 10..14 stand for the FIVE navigation targets in this synthetic vocabulary.
    # Six labels include native end-of-turn; these are NOT real navigation labels.
    ids = torch.tensor([[1, 102, 101, 101, 101, 101, 103, 7, 10, 11, 12, 13, 14, 2]])
    labels = torch.full_like(ids, -100)
    labels[:, -6:] = ids[:, -6:]
    return dict(input_ids=ids, attention_mask=torch.ones_like(ids),
                position_ids=torch.arange(ids.shape[1]).view(1, 1, -1).expand(3, 1, -1),
                pixel_values_videos=torch.randn(16, 1536), video_grid_thw=torch.tensor([[1, 4, 4]]),
                labels=labels)


def test_known_optical_axis_and_body_yaw():
    cal = calibration((16, 16))
    # One 16x16 patch is centred on the principal point.
    ray = patch_rays(cal, torch.tensor([[1, 1, 1]]), 16, 1)[0]
    torch.testing.assert_close(ray[:3], torch.tensor([.1, -.2, .3]))
    torch.testing.assert_close(ray[3:], torch.tensor([1., 0., 0.]))
    # +90deg yaw about body +z rotates body-forward into body-left.
    rotated = calibration((16, 16), [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    ray_rot = patch_rays(rotated, torch.tensor([[1, 1, 1]]), 16, 1)[0]
    torch.testing.assert_close(ray_rot[3:], torch.tensor([0., 1., 0.]))
    torch.testing.assert_close(ray_rot[:3], ray[:3])


def test_inverse_extrinsic_converted_at_input():
    cal = calibration()
    data = cal.to_dict()
    data["T_cam_from_body"] = torch.linalg.inv(cal.T_body_from_cam).tolist()
    del data["T_body_from_cam"]
    restored = CameraCalibration.from_dict(data)
    torch.testing.assert_close(restored.T_body_from_cam, cal.T_body_from_cam)
    with pytest.raises(ValueError, match="exactly one"):
        CameraCalibration.from_dict({**data, "T_body_from_cam": cal.T_body_from_cam.tolist()})
    with pytest.raises(ValueError, match="convention"):
        CameraCalibration.from_dict({"K": cal.K.tolist()})


def test_invalid_calibration_fails():
    cal = calibration()
    t = torch.eye(4)
    t[0, 0] = 2
    with pytest.raises(ValueError, match="rigid rotation"):
        CameraCalibration(cal.K, t, cal.image_size)
    with pytest.raises(ValueError, match="invertible"):
        CameraCalibration([[0, 0, 0], [0, 1, 0], [0, 0, 1]], cal.T_body_from_cam, (64, 64))


def test_resize_crop_pad_intrinsics_preserve_corresponding_rays():
    cal = calibration((80, 120))
    resized = cal.resized((64, 96))
    p_old = torch.tensor([41., 23., 1.], dtype=torch.float64)
    p_new = torch.tensor([(41 + .5) * .8 - .5, (23 + .5) * .8 - .5, 1.], dtype=torch.float64)
    torch.testing.assert_close(torch.linalg.solve(cal.K, p_old),
                               torch.linalg.solve(resized.K, p_new))
    # Crop left=10/top=7, pad left=3/top=2; actual output size supplied explicitly.
    a = torch.tensor([[1., 0., -7.], [0., 1., -5.], [0., 0., 1.]], dtype=torch.float64)
    adjusted = cal.transformed(a, (70, 110))
    torch.testing.assert_close(torch.linalg.solve(cal.K, p_old),
                               torch.linalg.solve(adjusted.K, a @ p_old))


def test_real_processor_patch_order_multi_frame_and_odd_padding():
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

    # Unique patch values reveal the ACTUAL HF permute order, not a second copy
    # of the geometry implementation. Three frames exercise duplicated last frame.
    h, w, p = 4, 6, 16
    codes = torch.arange(h * w).reshape(h, w).repeat_interleave(p, 0).repeat_interleave(p, 1)
    video = torch.stack([codes.expand(3, -1, -1).float() + 100 * t for t in range(3)])
    vp = Qwen3VLVideoProcessor()
    processed = vp._preprocess([video], do_resize=False, do_rescale=False, do_normalize=False,
                               patch_size=p, temporal_patch_size=2, merge_size=2,
                               return_tensors="pt")
    pixels = processed["pixel_values_videos"]
    assert processed["video_grid_thw"].tolist() == [[2, h, w]]
    cal = calibration((h * p, w * p))
    rays = patch_rays(cal, processed["video_grid_thw"], p, 2)
    assert rays.shape == (2 * h * w, 6)
    for i, raw in enumerate(pixels):
        code = int(raw[0].item()) % 100
        row, col = divmod(code, w)
        uv = torch.tensor([(col + .5) * p - .5, (row + .5) * p - .5, 1.], dtype=torch.float64)
        d = cal.T_body_from_cam[:3, :3] @ torch.linalg.solve(cal.K, uv)
        torch.testing.assert_close(rays[i, 3:], (d / d.norm()).float())
    torch.testing.assert_close(rays[:h * w], rays[h * w:])
    # Flattened Conv3D input channel/time/pixel layout: padded third/fourth agree.
    torch.testing.assert_close(pixels[h * w:].reshape(-1, 3, 2, p, p)[:, :, 0],
                               pixels[h * w:].reshape(-1, 3, 2, p, p)[:, :, 1])


def test_post_pool_uses_original_grid_and_segment_order():
    cal = calibration()
    sample = {"camera_calibration": cal, "video_segments": [
        {"video": torch.zeros(3, 3, 64, 64), "pool_spatial": 2},
        {"video": torch.zeros(2, 3, 64, 64), "pool_spatial": 1},
    ]}
    inputs = {"video_grid_thw": torch.tensor([[2, 2, 2], [1, 4, 4]]),
              "_original_video_grid_thw": torch.tensor([[2, 4, 4], [1, 4, 4]]),
              "pixel_values_videos": torch.zeros(48, 1536)}
    rays = geometry_for_sample(sample, inputs, patch_size=16, merge_size=2, pool_stage="post_vit")
    torch.testing.assert_close(rays[:16], rays[16:32])
    torch.testing.assert_close(rays[:16], rays[32:])
    with pytest.raises(ValueError, match="post_vit"):
        geometry_for_sample(sample, inputs, patch_size=16, merge_size=2, pool_stage="pre_vit")
    with pytest.raises(ValueError, match="requires camera_calibration"):
        geometry_for_sample({**sample, "camera_calibration": None}, inputs,
                            patch_size=16, merge_size=2, pool_stage="post_vit")


def test_zero_init_full_hf_logits_and_loss_equal_baseline(tiny_model):
    batch = synthetic_batch()
    with torch.no_grad():
        baseline = tiny_model(**batch)
    original_keys = set(tiny_model.state_dict())
    mlp = enable_geometry(tiny_model)
    assert mlp[-1].out_features == tiny_model.config.vision_config.hidden_size
    assert set(tiny_model.state_dict()) - original_keys == {
        f"model.visual.geometry_mlp.{name}" for name in mlp.state_dict()
    }
    rays = patch_rays(calibration(), batch["video_grid_thw"], 16, 2)
    with geometry_context(tiny_model, rays), torch.no_grad():
        augmented = tiny_model(**batch)
    assert torch.equal(baseline.logits, augmented.logits)
    assert torch.equal(baseline.loss, augmented.loss)
    with pytest.raises(ValueError, match="missing"):
        tiny_model(**batch)
    with pytest.raises(ValueError, match="missing"):
        with geometry_context(tiny_model, None):
            pass
    with pytest.raises(ValueError, match="disabled"):
        with geometry_context(SimpleNamespace(), rays):
            pass


def test_native_lm_loss_gradients_only_geometry_and_second_backward(tiny_model):
    batch = synthetic_batch()
    frozen = {name: p.detach().clone() for name, p in tiny_model.named_parameters()}
    mlp = enable_geometry(tiny_model)
    parameters = freeze_for_geometry_training(tiny_model)
    names = [name for name, p in tiny_model.named_parameters() if p.requires_grad]
    assert len(names) == 4 and all(".geometry_mlp." in name for name in names)
    optimizer = torch.optim.SGD(parameters, lr=.1)
    batch["_patch_rays"] = patch_rays(calibration(), batch["video_grid_thw"], 16, 2)
    output = forward_training_batch(tiny_model, batch)
    assert torch.isfinite(output.loss) and output.loss.requires_grad
    output.loss.backward()
    assert mlp[-1].weight.grad.abs().sum() > 0
    assert mlp[-1].bias.grad.abs().sum() > 0
    assert torch.count_nonzero(mlp[0].weight.grad) == 0
    assert torch.count_nonzero(mlp[0].bias.grad) == 0
    assert all(p.grad is None for name, p in tiny_model.named_parameters() if name in frozen)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    output = forward_training_batch(tiny_model, batch)
    output.loss.backward()
    for p in parameters:
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    assert all(torch.equal(p, frozen[name]) for name, p in tiny_model.named_parameters() if name in frozen)


def test_save_reload_nonzero_adapter_and_output(tiny_model, tmp_path):
    batch = synthetic_batch()
    clone = copy.deepcopy(tiny_model)
    mlp = enable_geometry(tiny_model)
    with torch.no_grad():
        mlp[-1].weight.normal_(0, .01)
    rays = patch_rays(calibration(), batch["video_grid_thw"], 16, 2)
    with geometry_context(tiny_model, rays):
        expected = tiny_model(**batch).logits.detach()
    save_geometry(tiny_model, tmp_path)
    restored = enable_geometry(clone, tmp_path)
    for key, value in mlp.state_dict().items():
        assert torch.equal(value, restored.state_dict()[key])
    with geometry_context(clone, rays):
        actual = clone(**batch).logits.detach()
    assert torch.equal(expected, actual)
    metadata = tmp_path / "geometry_config.json"
    metadata.write_text(metadata.read_text().replace(CONVENTION, "wrong_axes"))
    with pytest.raises(ValueError, match="mismatch"):
        load_geometry(clone, tmp_path)


def test_calibration_is_episode_local_and_input_size_checked():
    from lightnav.inference.policies import NavigationPolicy

    engine = SimpleNamespace(bundle=SimpleNamespace(video_size=(64, 64), slowfast_tiers=None,
                                                   geometry_enabled=True), reset_episode_state=lambda: None)
    policy = NavigationPolicy(engine, num_history_frames=3)
    cal = calibration((80, 120))
    policy.reset("go", camera_calibration=cal)
    frame = np.zeros((80, 120, 3), np.uint8)
    policy.observe(frame)
    policy.observe(frame)
    assert policy.geometry_kwargs()["camera_calibration"] is cal
    assert policy._get_video_tensor().shape == (2, 3, 64, 64)
    with pytest.raises(ValueError, match="source size"):
        policy.observe(np.zeros((40, 60, 3), np.uint8))
    policy.reset("next episode")
    with pytest.raises(ValueError, match="calibration"):
        policy.observe(frame)
    assert policy._buffer_len == 0


def test_unsupported_backend_rejected_before_loading():
    from lightnav.inference.config import InferenceConfig
    from lightnav.inference.engine import build_engine

    with pytest.raises(ValueError, match="hf backend"):
        build_engine(InferenceConfig(backend="vllm_local", geometry_enabled=True))


def test_real_hf_generate_zero_init_and_engine_calibration_plumbing(tiny_model, monkeypatch):
    from lightnav.inference.engine import VLNInferenceEngine

    batch = synthetic_batch()
    batch.pop("labels")
    batch.pop("position_ids")
    prompt = batch["input_ids"][:, :8]
    batch["input_ids"] = prompt
    batch["attention_mask"] = torch.ones_like(prompt)
    kwargs = dict(max_new_tokens=2, do_sample=False, pad_token_id=0, eos_token_id=2)
    with torch.no_grad():
        expected = tiny_model.generate(**batch, **kwargs)
    enable_geometry(tiny_model)
    rays = patch_rays(calibration(), batch["video_grid_thw"], 16, 2)
    with geometry_context(tiny_model, rays), torch.no_grad():
        actual = tiny_model.generate(**batch, **kwargs)
    assert torch.equal(expected, actual)
    # _generate_hf consumes the rays, rather than leaking unknown kwargs into HF.
    tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=2,
                                decode=lambda ids, **kwargs: str(ids.tolist()))
    bundle = SimpleNamespace(model=tiny_model, device=torch.device("cpu"), tokenizer=tokenizer,
                             num_history_frames=4, slowfast_tiers=None)
    engine = VLNInferenceEngine(bundle)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    processed = {**batch, "input_ids": prompt[0], "attention_mask": torch.ones_like(prompt[0]),
                 "_patch_rays": rays}
    text, _ = engine._generate_hf(processed, 2)
    assert text == str(expected[0, prompt.shape[1]:].tolist())
    with pytest.raises(ValueError, match="calibration"):
        engine._generate_hf({k: v for k, v in processed.items() if k != "_patch_rays"}, 2)


def test_real_local_processor_five_targets_post_pool_training(tiny_model):
    """Real local tokenizer/processor; SYNTHETIC images and five fabricated labels."""
    from lightnav.data_processor import Qwen3VLDataProcessor
    from lightnav.geometry_training import build_training_sample, prepare_training_batch
    from lightnav.inference.model import ModelBundle, _position_id_func_from_config
    from lightnav.processing import VLNQwen3VLProcessor, enable_post_vit_pool, get_post_vit_target

    path = Path(os.environ.get("LIGHTNAV_TEST_PROCESSOR", "checkpoints/LightNav-0"))
    if not (path / "tokenizer_config.json").is_file():
        pytest.skip("local LightNav processor configs unavailable; no network download")
    processor = VLNQwen3VLProcessor.from_pretrained(str(path), local_files_only=True)
    dp = Qwen3VLDataProcessor(processor, model_max_length=8192, video_fps=4,
                              video_pool_enable=True, video_pool_spatial=2,
                              video_pool_stage="post_vit", video_size=(64, 96),
                              position_id_func=_position_id_func_from_config(str(path)))
    tiny_model.resize_token_embeddings(len(processor.tokenizer), mean_resizing=False)
    for field, token in [("image_token_id", "<|image_pad|>"), ("video_token_id", "<|video_pad|>"),
                         ("vision_start_token_id", "<|vision_start|>"),
                         ("vision_end_token_id", "<|vision_end|>")]:
        setattr(tiny_model.config, field, processor.tokenizer.convert_tokens_to_ids(token))
    enable_post_vit_pool(tiny_model, 2)
    tiny_model._post_vit_target = get_post_vit_target(tiny_model)
    bundle = ModelBundle(tiny_model, processor, dp, torch.device("cpu"), video_size=(64, 96),
                         video_fps=4, pool_enable=True, pool_spatial=2, pool_stage="post_vit",
                         action_method="rvq", geometry_enabled=True)
    labels = "<apos_1><opos_2><act_l0_3><act_l1_4><act_l2_5>"
    frames = [np.full((80, 120, 3), i * 10, np.uint8) for i in range(8)]
    sample = build_training_sample(bundle, frames, "Walk to the door.", labels,
                                   calibration((80, 120)))
    disabled = dp.process_sample(sample)
    assert "_patch_rays" not in disabled
    dp.geometry_enabled = True
    enabled = dp.process_sample(sample)
    for key in disabled:
        if isinstance(disabled[key], torch.Tensor):
            assert torch.equal(disabled[key], enabled[key]), key
    expected_ids = processor.tokenizer.encode(labels, add_special_tokens=False)
    supervised = enabled["labels"][enabled["labels"] != -100].tolist()
    assert len(expected_ids) == 5
    assert any(supervised[i:i + 5] == expected_ids for i in range(len(supervised) - 4))
    assert enabled["_patch_rays"].shape == (4 * 4 * 6, 6)
    batch = prepare_training_batch(bundle, sample)
    assert batch["labels"].ndim == 2 and batch["position_ids"].shape[:2] == (3, 1)
    mlp = enable_geometry(tiny_model)
    freeze_for_geometry_training(tiny_model)
    output = forward_training_batch(tiny_model, batch)
    assert torch.isfinite(output.loss)
    output.loss.backward()
    assert torch.isfinite(mlp[-1].weight.grad).all() and mlp[-1].weight.grad.abs().sum() > 0
    assert tiny_model._post_vit_target._post_vit_original_grid is None
    with pytest.raises(ValueError, match="exactly apos"):
        build_training_sample(bundle, frames, "go", "placeholder", calibration((80, 120)))

    # Exercise the real SlowFast sampler too; no future frames, no additional model.
    from lightnav.slowfast import DEFAULT_SLOWFAST_TIERS_SPAN, validate_slowfast_tiers

    bundle.slowfast_tiers = validate_slowfast_tiers(DEFAULT_SLOWFAST_TIERS_SPAN)
    sf_sample = build_training_sample(bundle, frames * 13, "go", labels, calibration((80, 120)))
    sf_inputs = dp.process_sample(sf_sample)
    assert sf_inputs["_patch_rays"].shape[0] == sf_inputs["pixel_values_videos"].shape[0]


def test_joint_lora_zero_init_training_and_checkpoint(tiny_model, tmp_path):
    from lightnav.vit_lora import ViTLoRAConfig, enable_vit_lora

    batch = synthetic_batch()
    batch["_patch_rays"] = patch_rays(calibration(), batch["video_grid_thw"], 16, 2)
    same_base = copy.deepcopy(tiny_model)
    mlp = enable_geometry(tiny_model)
    with torch.no_grad():
        mlp[-1].weight.normal_(0, .01)  # Both runs use the exact same nonzero MLP.
        expected = forward_training_batch(tiny_model, batch).logits

    frozen = {name: p.detach().clone() for name, p in tiny_model.named_parameters()
              if ".geometry_mlp." not in name}
    lora = enable_vit_lora(tiny_model, ViTLoRAConfig(rank=8, alpha=16, num_layers=1))
    assert set(lora) == {"blocks.1.attn.qkv", "blocks.1.attn.proj"}
    assert sum(p.numel() for a in lora.values() for p in a.parameters()) == 8 * (4 + 2) * 32
    trainable = {
        f"model.visual.geometry_mlp.{name}" for name, _ in mlp.named_parameters()
    } | {
        f"model.visual.{path}.lora.{name}" for path, a in lora.items() for name, _ in a.named_parameters()
    }
    optimizer = torch.optim.AdamW(freeze_for_geometry_training(tiny_model), lr=.001)
    assert {n for n, p in tiny_model.named_parameters() if p.requires_grad} == trainable
    out = forward_training_batch(tiny_model, batch)
    assert torch.equal(out.logits, expected)
    before = {n: p.detach().clone() for n, p in tiny_model.named_parameters() if n in trainable}
    out.loss.backward()
    for adapter in lora.values():
        assert torch.count_nonzero(adapter.A.weight.grad) == 0
        assert torch.isfinite(adapter.B.weight.grad).all()
        assert adapter.B.weight.grad.abs().sum() > 0
    assert mlp[-1].weight.grad.abs().sum() > 0
    optimizer.step()
    assert any(not torch.equal(before[n], p) for n, p in tiny_model.named_parameters()
               if ".geometry_mlp." in n)
    assert all(not torch.equal(before[n], p) for n, p in tiny_model.named_parameters()
               if n.endswith(".lora.B.weight"))
    optimizer.zero_grad(set_to_none=True)
    out = forward_training_batch(tiny_model, batch)
    out.loss.backward()
    assert all(a.A.weight.grad.abs().sum() > 0 for a in lora.values())
    assert all(p.grad is None and torch.equal(p, frozen[n])
               for n, p in tiny_model.named_parameters() if n in frozen)

    save_geometry(tiny_model, tmp_path)
    enable_geometry(same_base, tmp_path)
    with torch.no_grad():
        reloaded = forward_training_batch(same_base, batch)
    assert torch.equal(out.logits.detach(), reloaded.logits)
    assert torch.equal(out.loss.detach(), reloaded.loss)


def test_invalid_lora_target_does_not_partially_install(tiny_model):
    from torch import nn

    from lightnav.vit_lora import ViTLoRAConfig, enable_vit_lora, vit_lora_modules

    enable_geometry(tiny_model)
    visual = tiny_model.model.visual
    visual.blocks[1].attn.proj = nn.Linear(32, 16)
    with pytest.raises(ValueError, match=r"blocks\.1\.attn\.proj"):
        enable_vit_lora(tiny_model, ViTLoRAConfig(num_layers=2))
    assert not vit_lora_modules(visual)

def test_sparse_causal_lm_loss_and_gradient_match_native(tiny_model):
    mlp = enable_geometry(tiny_model)
    params = freeze_for_geometry_training(tiny_model)
    with torch.no_grad():
        mlp[-1].weight.normal_(std=.01)
    batch = synthetic_batch()
    batch["_patch_rays"] = torch.randn(16, 6)
    dense = forward_training_batch(tiny_model, batch)
    sparse = forward_training_batch(tiny_model, batch, supervised_only=True)
    torch.testing.assert_close(dense.loss, sparse.loss / len(sparse.targets))
    torch.testing.assert_close(sparse.logits, dense.logits[:, :-1][batch["labels"][:, 1:] != -100])
    for a, b in zip(torch.autograd.grad(dense.loss, params),
                    torch.autograd.grad(sparse.loss / len(sparse.targets), params)):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-7)


def test_pose_rope_native_identity_rotation_and_checkpoint(tiny_model, tmp_path):
    from lightnav.pose_rope import enable_pose_rope, patch_grid, pose_rope_context, rotation_offsets

    enable_geometry(tiny_model)
    visual = tiny_model.model.visual
    cal = calibration((64, 64))
    grid = torch.tensor([[1, 4, 4]])
    original = visual.rot_pos_emb(grid)
    native_rays = patch_rays(cal, grid, 16, 2)
    delta, valid = rotation_offsets(native_rays, grid, cal, 16, 2)
    assert valid.all() and torch.count_nonzero(delta) == 0
    assert patch_grid(4, 4, 2)[:4].tolist() == [[0, 0], [0, 1], [1, 0], [1, 1]]
    angle = .13
    c, s = np.cos(angle), np.sin(angle)
    yaw = calibration((64, 64), [[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    yaw_rays = patch_rays(yaw, grid, 16, 2)
    yaw_delta, valid = rotation_offsets(yaw_rays, grid, cal, 16, 2)
    assert valid.any() and (~valid).any() and (yaw_delta[valid, 1] < 0).all()
    roll = calibration((64, 64), [[1., 0., 0.], [0., c, -s], [0., s, c]])
    roll_delta, valid = rotation_offsets(patch_rays(roll, grid, 16, 2), grid, cal, 16, 2)
    assert roll_delta[valid, 0].min() < 0 < roll_delta[valid, 0].max()
    assert roll_delta[valid, 1].min() < 0 < roll_delta[valid, 1].max()

    batch = synthetic_batch()
    batch['_patch_rays'] = yaw_rays
    stock = forward_training_batch(tiny_model, batch)
    enable_pose_rope(tiny_model, cal)
    freeze_for_geometry_training(tiny_model)
    batch['_pose_rope_delta'] = yaw_delta
    out = forward_training_batch(tiny_model, batch)
    assert torch.equal(out.logits, stock.logits) and torch.equal(out.loss, stock.loss)
    out.loss.backward()
    assert torch.isfinite(visual.pose_rope_alpha.grad) and visual.pose_rope_alpha.grad.abs() > 0
    with torch.no_grad():
        visual.pose_rope_alpha.fill_(.5)
    with pose_rope_context(tiny_model, yaw_delta):
        assert not torch.equal(visual.rot_pos_emb(grid), original)
    save_geometry(tiny_model, tmp_path)
    with torch.no_grad():
        visual.pose_rope_alpha.zero_()
    load_geometry(tiny_model, tmp_path)
    assert visual.pose_rope_alpha.item() == .5
