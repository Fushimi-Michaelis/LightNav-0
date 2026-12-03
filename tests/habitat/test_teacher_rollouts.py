import json
from pathlib import Path

import numpy as np

from lightnav.habitat.teacher_rollouts import (
    FIELDS,
    export_indexes,
    extract_teacher_tokens,
    point_evidence,
    published_summaries,
    write_json,
    write_jsonl,
)


class Tokenizer:
    tokens = {
        101: '<apos_1>', 102: '<opos_1>', 103: '<act_l0_6>',
        104: '<act_l1_122>', 105: '<act_l2_174>', 106: '<|im_end|>',
        107: '<act_l0_256>', 108: '<apos_1299>', 109: '<opos_0>',
    }

    def convert_ids_to_tokens(self, ids):
        return [self.tokens[i] for i in ids]


def test_teacher_tokens_preserve_id_and_position():
    ids = [101, 102, 103, 104, 105, 106]
    tokens, error = extract_teacher_tokens(ids, Tokenizer(), [256] * 3)
    assert error is None
    assert tuple(tokens) == FIELDS
    assert [ids[t['position']] for t in tokens.values()] == ids[:-1]
    assert tokens['act_l2'] == {'id': 105, 'token': '<act_l2_174>', 'code': 174, 'position': 4}

    for invalid in (ids[1:], [*ids, 101], [ids[1], ids[0], *ids[2:]], [101, 102, 107, 104, 105]):
        invalid_tokens, reason = extract_teacher_tokens(invalid, Tokenizer(), [256] * 3)
        assert invalid_tokens is None and reason


def test_point_projection_keeps_missing_invalid_and_special_distinct():
    tokens, _ = extract_teacher_tokens([101, 102, 103, 104, 105], Tokenizer(), [256] * 3)
    cal = {'image_size': [270, 480], 'K': [[140, 0, 239.5], [0, 140, 134.5], [0, 0, 1]]}
    depth = np.full(cal['image_size'], 2, dtype=np.float32)
    obs = {'rollout_camera_calibration': cal, 'rollout_depth_optical_z_m': depth}
    point = point_evidence(tokens, obs)['apos']
    assert point['status'] == 'estimated_3d'
    assert point['optical_z_m'] == 2
    x, y = point['depth_pixel_xy']
    assert np.isclose(point['camera_xyz_m_estimate'][2], 2)
    depth[y, x] = np.nan
    assert point_evidence(tokens, obs)['apos']['status'] == 'invalid_depth'
    del obs['rollout_depth_optical_z_m']
    assert point_evidence(tokens, obs)['apos']['status'] == 'missing_depth'
    stop, _ = extract_teacher_tokens([108, 109, 103, 104, 105], Tokenizer(), [256] * 3)
    assert point_evidence(stop, obs) == {'apos': {'status': 'special_token'}, 'opos': {'status': 'special_token'}}


def test_success_index_retains_real_stop_and_repeat_export_does_not_duplicate(tmp_path):
    summaries = []
    for eid, success in [('1', True), ('2', False)]:
        folder = tmp_path/'episodes'/eid
        folder.mkdir(parents=True)
        summary = {'episode_id': eid, 'scene_id': 'mp3d/test/test.glb', 'cohort': 'primary',
                   'trajectory_id': eid, 'joint_pose_id': 'joint', 'instruction': 'Stop',
                   'camera_calibration_std': {}, 'success': success}
        write_json(folder/'summary.json', summary)
        summaries.append(summary)
        stop, _ = extract_teacher_tokens([108, 109, 103, 104, 105], Tokenizer(), [256] * 3)
        write_jsonl(folder/'decisions.jsonl', [
            {'decision_id': 0, 'teacher_label_valid': False, 'controller_fallback': True},
            {'decision_id': 1, 'teacher_label_valid': True, 'teacher_tokens_std': stop,
             'execution': {'terminated': True}},
        ])

    for _ in range(2):
        recorded = list(published_summaries(tmp_path, summaries))
        export_indexes(tmp_path, recorded)
        assert len((tmp_path/'episode_stats.jsonl').read_text().splitlines()) == 2
        row = json.loads((tmp_path/'teacher_index.jsonl').read_text())
        assert row['episode_id'] == '1'
        assert row['decision_id'] == 1 and row['execution']['terminated']
        assert row['teacher_tokens_std']['apos']['token'] == '<apos_1299>'
        assert Path(row['frame_states']) == Path('episodes/1/frames.jsonl')
