"""Capture tool (W9.2) with a fake robot and a fake camera: rest check, saving, solving."""
import ast
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import solve_stations
from handeye import capture as hc, franka, geometry as g, io, solve, synthetic
from handeye.board import FLANGE_BOARD
from test_solve_stations import SERIAL, _board_in_cam, _scene

ROOT = Path(__file__).resolve().parents[1]
K, SIZE = synthetic.K_D435, synthetic.SIZE_D435
RATE = 30.0  # Hz, franka_state_controller's default publish rate
Q0 = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])  # ready pose


def flat(T):
    return T.reshape(-1, order='F')  # libfranka order


def sample(t, q, dq=0.0, F_T_EE=None):
    F = franka.T_FLANGE_TCP if F_T_EE is None else F_T_EE
    return hc.RobotSample(t, np.asarray(q, float), np.full(7, dq), flat(franka.flange(q) @ F),
                          flat(F), 1)


def still(detector, q, t0, t1, dq=0.0):
    for t in np.arange(t0, t1, 1.0 / RATE):
        detector.add(sample(t, q, dq))


# -- rest check -----------------------------------------------------------------------------

def test_rest_when_still():
    d = hc.RestDetector()
    still(d, Q0, 0.0, 2.0)
    rest, why = d.rest(2.0)
    assert rest is not None, why
    assert np.allclose(rest['q'], Q0) and rest['samples'] >= 14
    assert np.allclose(rest['flange'], franka.flange(Q0), atol=1e-12)


@pytest.mark.parametrize('case', ['moving', 'creeping', 'gap', 'stale', 'short', 'empty'])
def test_no_rest(case):
    d = hc.RestDetector()
    if case == 'moving':
        still(d, Q0, 0.0, 2.0, dq=0.01)
    elif case == 'creeping':  # dq reads 0, but q drifts 1 mrad over the window
        for t in np.arange(0.0, 2.0, 1.0 / RATE):
            d.add(sample(t, Q0 + 2e-3 * t, 0.0))
    elif case == 'gap':
        still(d, Q0, 0.0, 1.6)
        still(d, Q0, 1.85, 2.0)
    elif case == 'stale':
        still(d, Q0, 0.0, 1.7)
    elif case == 'short':
        still(d, Q0, 1.7, 2.0)
    rest, why = d.rest(2.0)
    assert rest is None, case
    assert why


def test_flange_from_column_major_state():
    """O_T_EE @ inv(F_T_EE) is the flange for any Desk end effector; row-major would be wrong."""
    q = np.array([0.3, -0.4, 0.2, -2.0, 0.1, 1.8, 0.5])
    for F in (np.eye(4), franka.T_FLANGE_TCP, g.make_transform(np.eye(3), (0, 0, 0.03))):
        O = franka.flange(q) @ F
        assert np.allclose(hc.robot_flange(flat(O), flat(F)), franka.flange(q), atol=1e-12)
        assert not np.allclose(hc.robot_flange(O.ravel(), F.ravel()), franka.flange(q), atol=1e-6)


# -- capture with fakes ---------------------------------------------------------------------

class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class FakeArm:
    """A robot that is moved by hand to joint angles ``q`` and then left still."""

    def __init__(self, clock):
        self.clock, self.detector, self.q = clock, hc.RestDetector(), Q0

    def move_to(self, q, settle=1.0):
        q0, t0 = self.q, self.clock.t
        for t in np.arange(t0, t0 + 1.0, 1.0 / RATE):  # 1 s of motion
            a = (t - t0) / 1.0
            self.detector.add(sample(t, q0 + a * (np.asarray(q) - q0), dq=0.2))
        still(self.detector, q, t0 + 1.0, t0 + 1.0 + settle)
        self.q, self.clock.t = np.asarray(q), t0 + 1.0 + settle


class FakeCamera:
    """Renders the board where the arm puts it. ``on_frame`` can disturb the arm meanwhile."""

    def __init__(self, arm, clock, setup, serial, on_frame=None):
        self.arm, self.clock, self.setup, self.serial = arm, clock, setup, serial
        self.spec, self.T_cam, self.T_board = _scene(setup)
        self.on_frame = on_frame

    def next_frame(self):
        B = _board_in_cam(self.setup, self.arm.q, self.T_cam, self.T_board)
        gray = synthetic.render(self.spec, B, K, SIZE, supersample=2)
        self.clock.t += 1.0 / 30
        frame = hc.Frame(self.clock.t, np.dstack([gray] * 3), None, self.serial)
        still(self.arm.detector, self.arm.q, self.clock.t - 1.0 / 30, self.clock.t + 1e-9)
        if self.on_frame:
            self.on_frame()
        return frame


def rig(tmp_path, setup, serial=None, on_frame=None):
    clock = Clock()
    arm = FakeArm(clock)
    role = 'wrist' if setup == solve.EYE_IN_HAND else 'head'
    cam = FakeCamera(arm, clock, setup, serial or SERIAL[role], on_frame)
    camera = {'serial': SERIAL[role], 'role': role, 'width': SIZE[0], 'height': SIZE[1],
              'K': K.tolist(), 'D': [0.0] * 5}
    writer = hc.SessionWriter(tmp_path, setup, camera, cam.spec, capture={'tool': 'test'})
    capturer = hc.Capturer(arm.detector, cam, writer, clock, cam.spec, K, np.zeros(5))
    return arm, cam, writer, capturer


def station_qs(setup, n, seed=0):
    """Joint angles of ``n`` stations whose board the camera sees (as test_solve_stations)."""
    from handeye import board as hb
    spec, T_cam, T_board = _scene(setup)
    poses = synthetic.make_dataset(setup, spec, n + 8, pixel_noise=0.0, robot_t_noise=0.0,
                                   robot_r_noise_deg=0.0, seed=seed).T_base_flange
    qs = []
    for A in poses:
        q = franka.ik(A, restarts=40, seed=len(qs))
        if q is None:
            continue
        img = synthetic.render(spec, _board_in_cam(setup, q, T_cam, T_board), K, SIZE)
        if hb.board_pose(hb.detect(img, spec), K, np.zeros(5),
                         min_corners=int(0.5 * spec.inner_corners))[0] is not None:
            qs.append(q)
        if len(qs) == n:
            return qs
    raise AssertionError('only {} views'.format(len(qs)))


@pytest.mark.parametrize('setup', solve.SETUPS)
def test_capture_then_solve(tmp_path, setup):
    """Hand-guide to each station, press SPACE, solve: the camera pose comes back."""
    arm, cam, writer, capturer = rig(tmp_path, setup)
    for i, q in enumerate(station_qs(setup, 12)):
        arm.move_to(q)
        record, msg = capturer.capture(holdout=i % 4 == 3)
        assert record is not None, msg
    lines = (tmp_path / 'stations.jsonl').read_text().splitlines()
    assert len(lines) == 12 and json.loads(lines[0])['rest']['samples'] >= 14
    report, _ = solve_stations.run(tmp_path)
    key = 'T_base_cam' if setup == solve.EYE_TO_HAND else 'T_flange_cam'
    dt, dr = g.difference(io.load_transform(tmp_path / 'result' / 'calibration.yaml', key),
                          cam.T_cam)
    assert dt < 2e-3 and dr < 0.2, (dt, dr)
    assert report['stations']['holdout'] == 3
    assert report['fk_vs_robot']['stations'] == 12 and report['fk_vs_robot']['max_mm'] < 1e-6
    assert report['gates']['passed']['fk_matches_robot']


def test_refuses_while_moving(tmp_path):
    arm, cam, writer, capturer = rig(tmp_path, solve.EYE_TO_HAND)
    arm.move_to(Q0, settle=0.2)  # let go 0.2 s ago
    record, msg = capturer.capture()
    assert record is None and 'not saved' in msg and not writer.stations


def test_refuses_if_arm_moves_during_frame(tmp_path):
    def bump():
        arm.detector.add(sample(arm.clock.t, arm.q, dq=0.05))
    arm, cam, writer, capturer = rig(tmp_path, solve.EYE_TO_HAND, on_frame=bump)
    arm.move_to(Q0)
    record, msg = capturer.capture()
    assert record is None and 'moved during the capture' in msg


def test_refuses_other_camera(tmp_path):
    arm, cam, writer, capturer = rig(tmp_path, solve.EYE_TO_HAND, serial='926522071805')
    arm.move_to(Q0)
    record, msg = capturer.capture()
    assert record is None and 'expected 927522073086' in msg


def test_wrong_fk_is_flagged(tmp_path):
    """Joint angles that don't match the robot's own flange pose fail the fk gate."""
    test_capture_then_solve(tmp_path, solve.EYE_TO_HAND)
    lines = [json.loads(x) for x in (tmp_path / 'stations.jsonl').read_text().splitlines()]
    lines[2]['q'][3] += 0.01  # e.g. a stale or misordered joint reading
    (tmp_path / 'stations.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in lines))
    report, _ = solve_stations.run(tmp_path)
    assert report['fk_vs_robot']['max_mm'] > 1.0
    assert not report['gates']['passed']['fk_matches_robot']


def test_writer_undo_and_resume(tmp_path):
    camera = {'serial': '1', 'role': 'head', 'width': 4, 'height': 3, 'K': np.eye(3).tolist(),
              'D': [0.0] * 5}
    w = hc.SessionWriter(tmp_path, 'eye_to_hand', camera, FLANGE_BOARD)
    rest = {'q': Q0, 'flange': np.eye(4), 'dq_max': 0.0, 'q_spread': 0.0, 'samples': 15,
            'mode': 'idle', 'end': 1.0}
    frame = hc.Frame(1.0, np.zeros((3, 4, 3), np.uint8), np.ones((3, 4), np.uint16), '1')
    for _ in range(3):
        w.add(frame, rest)
    assert w.undo()['id'] == 2
    assert (tmp_path / 'discarded' / '002_color.png').exists()
    w2 = hc.SessionWriter(tmp_path, 'eye_to_hand', camera, FLANGE_BOARD)  # resume
    assert w2.next_id() == 2 and w2.add(frame, rest)['id'] == 2
    session = io.load_session(tmp_path)
    assert [s.id for s in session.stations] == [0, 1, 2]
    assert session.stations[0].depth.exists()
    with pytest.raises(ValueError):
        hc.SessionWriter(tmp_path, 'eye_in_hand', camera, FLANGE_BOARD)


# -- runs on the lab PC (Python 3.8, no scipy) ------------------------------------------------

LAB_FILES = ['capture_stations.py', 'handeye/capture.py', 'handeye/board.py',
             'handeye/geometry.py', 'handeye/__init__.py']


@pytest.mark.parametrize('name', LAB_FILES)
def test_python38_syntax(name):
    ast.parse((ROOT / name).read_text(), filename=name, feature_version=(3, 8))


def test_imports_without_scipy_ros_or_realsense():
    code = ("import sys; sys.modules['scipy'] = None; sys.modules['rospy'] = None; "
            "sys.modules['pyrealsense2'] = None; sys.path.insert(0, %r); "
            "import capture_stations; from handeye.board import FLANGE_BOARD; "
            "FLANGE_BOARD.board()" % str(ROOT))
    subprocess.run([sys.executable, '-c', code], check=True, cwd=str(ROOT))


# -- OpenCV older than 4.7 on the lab PC (no ChArUco detector) --------------------------------

def _rendered(setup):
    spec, T_cam, T_board = _scene(setup)
    q = station_qs(setup, 1)[0]
    return spec, synthetic.render(spec, _board_in_cam(setup, q, T_cam, T_board), K, SIZE)


@pytest.mark.parametrize('setup', solve.SETUPS)
def test_markers_only_view(setup):
    spec, gray = _rendered(setup)
    view = hc.board_view(gray, spec, K, np.zeros(5), hc.BoardDetector(spec, full=False))
    assert not view['checked'] and view['pose'] is None
    assert view['markers'] == spec.squares_x * spec.squares_y // 2  # all markers, only this board's
    assert 'not checked' in view['reason']
    img = hc.preview(np.dstack([gray] * 3), view, [('x', (255, 255, 255))])
    assert img.shape[:2] == (SIZE[1] // 2, SIZE[0] // 2)


def test_old_opencv_api(monkeypatch):
    """The OpenCV 4.2 call shape: cv2.aruco.detectMarkers with DetectorParameters_create()."""
    import types
    import cv2
    calls, new = [], cv2.aruco.ArucoDetector  # the stand-in runs after cv2.aruco is replaced

    def detectMarkers(gray, dictionary, parameters=None):
        calls.append(parameters)
        return new(dictionary).detectMarkers(gray)
    old = types.SimpleNamespace(
        getPredefinedDictionary=cv2.aruco.getPredefinedDictionary,
        DICT_4X4_100=cv2.aruco.DICT_4X4_100, DICT_4X4_50=cv2.aruco.DICT_4X4_50,
        detectMarkers=detectMarkers, DetectorParameters_create=lambda: 'params',
        drawDetectedMarkers=cv2.aruco.drawDetectedMarkers)
    spec, gray = _rendered(solve.EYE_TO_HAND)
    monkeypatch.setattr(hc.cv, 'aruco', old)
    det = hc.BoardDetector(spec)
    assert not det.full
    view = hc.board_view(gray, spec, K, np.zeros(5), det)
    assert view['markers'] == 12 and calls == ['params']


def test_capture_with_markers_only(tmp_path):
    arm, cam, writer, capturer = rig(tmp_path, solve.EYE_TO_HAND)
    capturer.detector = hc.BoardDetector(cam.spec, full=False)
    arm.move_to(station_qs(solve.EYE_TO_HAND, 1)[0])
    record, msg = capturer.capture()
    assert record is not None and 'pose not checked' in msg
    assert record['board']['checked'] is False and record['board']['markers'] == 12
