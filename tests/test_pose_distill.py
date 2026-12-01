"""Geometry, token ordering and KL isolation for the cross-view experiment."""

import json
from pathlib import Path

import numpy as np
import torch

from lightnav.pose_pairs import REASONS, dense_patch_matches, patch_rows
from lightnav.vision_distill import bilinear_features, select_matches, vision_kl


def test_dense_matches_identity_translation_and_occlusion():
    camera = {'K': [[36., 0., 31.5], [0., 36., 31.5], [0., 0., 1.]],
              'T_body_from_cam': np.eye(4), 'image_size': [64,64]}
    depth = np.full((64,64), 3.)
    same = dense_patch_matches(camera, camera, depth, depth, model_hw=(64,64))
    assert same['valid'].all()
    np.testing.assert_allclose(same['ref_rc'], patch_rows(4,4,2), atol=1e-6)
    shifted = {**camera, 'T_body_from_cam': np.eye(4)}
    shifted['T_body_from_cam'][2,3] = .25
    displaced = dense_patch_matches(shifted, camera, depth, depth+.25, model_hw=(64,64))
    assert displaced['valid'].all()
    assert (displaced['ref_rc'][0] > same['ref_rc'][0]).all()
    blocked = dense_patch_matches(camera, camera, depth, depth*.5, model_hw=(64,64))
    assert not blocked['valid'].any()
    np.testing.assert_equal(blocked['reason'], np.full(16, REASONS.index('occluded')))


def test_bilinear_order_and_kl_teacher_detach():
    rc = torch.tensor(patch_rows(4,4,2)).float()
    features = torch.stack((rc[:,0],rc[:,1]), -1)
    result = bilinear_features(features, torch.tensor([[1.5,2.75],[0.,3.]]),4,4,2)
    torch.testing.assert_close(result, torch.tensor([[1.5,2.75],[0.,3.]]))
    student = torch.tensor([[1.,0.,-1.],[-1.,1.,0.]],requires_grad=True)
    teacher = student.detach().clone().requires_grad_()
    same, ent = vision_kl(student, teacher, .1)
    different, _ = vision_kl(student, teacher.flip(0), .1)
    assert same == 0 and different > 1 and ent > 0
    different.backward()
    assert student.grad.norm() > 0 and teacher.grad is None
    empty, _ = vision_kl(student[:0], teacher[:0], .1)
    assert empty == 0


def test_select_current_tubelet_rows_in_collated_batch():
    examples = [{'_current_tubelet':(2,2),'_patch_rays':torch.empty(4,6)},
                {'_current_tubelet':(0,2),'_patch_rays':torch.empty(5,6)}]
    cached = [(torch.tensor([1]),torch.tensor([[1.,.5]])),
              (torch.tensor([0]),torch.tensor([[.4,.1]]))]
    features, labels = select_matches(torch.arange(9)[:,None],examples,cached)
    assert features.squeeze(-1).tolist() == [3,4]
    torch.testing.assert_close(labels, torch.tensor([[1.,.5],[.4,.1]]))


def test_habitat_standard_mount_matches_reference(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root/'habitat_server'))
    from lightnav_habitat.viewpoint import mount_calibration

    cal = mount_calibration({'rotation_xyzw':[0,0,0,1],'height_m':.88},(270,480),120)
    assert cal == json.loads((root/'configs/pose_rope_reference.json').read_text())
