"""End to end: rendered images and joint angles in a session folder -> calibration file."""
import json

import cv2 as cv
import numpy as np
import pytest
import yaml

import solve_stations
from handeye import franka, geometry as g, io, solve, synthetic
from handeye.board import FLANGE_BOARD, TABLE_BOARD

K, SIZE = synthetic.K_D435, synthetic.SIZE_D435
SERIAL = {'head': '927522073086', 'wrist': '926522071805'}


def _scene(setup):
    if setup == solve.EYE_IN_HAND:
        spec = TABLE_BOARD
        T_board = g.make_transform(np.diag([1.0, -1.0, -1.0]),
                                   (*synthetic.TABLE_T_BASE_BOARD_XY, 0.0))  # as the generator
        return spec, synthetic.WRIST_T_FLANGE_CAM, T_board
    spec = FLANGE_BOARD
    R_fb = np.diag([1.0, -1.0, -1.0])
    T_board = g.make_transform(R_fb, -R_fb @ spec.centre + (0.0, 0.0, 0.006))  # T_flange_board
    return spec, g.look_at(synthetic.HEAD_EYE, synthetic.HEAD_TARGET), T_board


def _board_in_cam(setup, q, T_cam, T_board):
    A = franka.flange(q)
    if setup == solve.EYE_IN_HAND:
        return g.invert(A @ T_cam) @ T_board
    return g.invert(T_cam) @ A @ T_board


def make_session(tmp_path, setup, n=14, seed=0, serial=None, size=SIZE):
    """Flange poses from the synthetic generator, joint angles by IK, rendered images."""
    from handeye import board as hb
    spec, T_cam, T_board = _scene(setup)
    role = 'wrist' if setup == solve.EYE_IN_HAND else 'head'
    poses = synthetic.make_dataset(setup, spec, n + 6, pixel_noise=0.0, robot_t_noise=0.0,
                                   robot_r_noise_deg=0.0, seed=seed).T_base_flange
    lines = []
    for A in poses:
        if len(lines) == n:
            break
        q = franka.ik(A, restarts=40, seed=len(lines))
        if q is None:
            continue
        B = _board_in_cam(setup, q, T_cam, T_board)
        img = synthetic.render(spec, B, K, SIZE)
        pose, _ = hb.board_pose(hb.detect(img, spec), K, np.zeros(5),
                                min_corners=int(0.5 * spec.inner_corners))
        if pose is None:
            continue
        i = len(lines)
        if size != SIZE:
            img = cv.resize(img, size)
        cv.imwrite(str(tmp_path / f'station_{i:03d}.png'), img)
        lines.append(json.dumps({'id': i, 'image': f'station_{i:03d}.png', 'q': q.tolist(),
                                 'serial': serial or SERIAL[role]}))
    assert len(lines) == n, f'only {len(lines)} views found'
    meta = {'setup': setup,
            'camera': {'serial': SERIAL[role], 'role': role, 'width': SIZE[0],
                       'height': SIZE[1], 'K': K.tolist(), 'D': [0.0] * 5},
            'board': spec.as_dict()}
    (tmp_path / 'session.yaml').write_text(yaml.safe_dump(meta))
    (tmp_path / 'stations.jsonl').write_text('\n'.join(lines) + '\n')
    return T_cam


@pytest.mark.parametrize('setup', solve.SETUPS)
def test_end_to_end(tmp_path, setup):
    T_cam = make_session(tmp_path, setup)
    report, record = solve_stations.run(tmp_path)
    key = 'T_base_cam' if setup == solve.EYE_TO_HAND else 'T_flange_cam'
    T_est = io.load_transform(tmp_path / 'result' / 'calibration.yaml', key)
    dt, dr = g.difference(T_est, T_cam)
    assert dt < 1.5e-3 and dr < 0.15, (dt, dr)
    assert report['stations']['holdout'] >= 2
    assert report['holdout']['rms_px'] < 0.5
    assert (tmp_path / 'result' / 'report.md').exists()
    assert len(record['data_sha256']) == 64


def test_serial_mismatch_stops(tmp_path):
    make_session(tmp_path, solve.EYE_IN_HAND, n=9, serial=SERIAL['head'])
    with pytest.raises(solve_stations.DataError, match='serial'):
        solve_stations.run(tmp_path)
    assert solve_stations.main([str(tmp_path)]) == 2


def test_image_size_mismatch_stops(tmp_path):
    make_session(tmp_path, solve.EYE_IN_HAND, n=9, size=(1280, 720))
    with pytest.raises(solve_stations.DataError, match='intrinsics'):
        solve_stations.run(tmp_path)


def test_drift_ratio():
    assert solve_stations.drift([0.3] * 6 + [0.9] * 6) == pytest.approx(3.0)
    assert solve_stations.drift([0.3, 0.3]) is None
