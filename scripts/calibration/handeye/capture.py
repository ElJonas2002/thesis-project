"""Station capture for the lab PC (W9.2): rest check, saving, preview. No ROS or RealSense here.

The script ``capture_stations.py`` feeds this module robot samples (from the ``franka_ros``
state topic) and camera frames (from ``pyrealsense2``). Keeping both out of this module lets
the tests run it with fakes.

Must run on the lab PC: Python 3.8, numpy, OpenCV with ``cv2.aruco`` (4.2 or newer), PyYAML.
No scipy, and no syntax newer than Python 3.8. OpenCV older than 4.7 has no ChArUco detector:
then the preview shows the board's ArUco markers only, and the pose is checked later by the
solver (which detects the board again, with its own OpenCV).
"""
import collections
import datetime as dt
import json
import os
from pathlib import Path
import shutil
import threading

import cv2 as cv
import numpy as np
import yaml

from . import board as hb

REST_DQ = 0.005        # rad/s: every joint below this ...
REST_SECONDS = 0.5     # ... for this long
MAX_SAMPLE_GAP = 0.15  # s: a larger gap in the state stream, or an older last sample, is no rest
MAX_Q_SPREAD = 2e-4    # rad: largest joint change over the rest window

# franka_msgs/FrankaState robot_mode values (franka_ros 0.10.1).
ROBOT_MODES = {0: 'other', 1: 'idle', 2: 'move', 3: 'guiding', 4: 'reflex', 5: 'user_stopped',
               6: 'automatic_error_recovery'}

RobotSample = collections.namedtuple('RobotSample', 't q dq O_T_EE F_T_EE mode')
RobotSample.__doc__ = ('One robot state: host receive time (s, monotonic), q and dq (7), '
                       'O_T_EE and F_T_EE (16 values, column-major as in libfranka), robot_mode.')
Frame = collections.namedtuple('Frame', 't color depth_mm serial')
Frame.__doc__ = ('One camera frame: host receive time (s, monotonic), colour image (BGR uint8), '
                 'depth aligned to colour (uint16 mm, 0 = invalid) or None, camera serial.')


def column_major(values):
    """A 4x4 matrix from libfranka's 16 column-major values."""
    return np.asarray(values, dtype=np.float64).reshape(4, 4, order='F')


def robot_flange(O_T_EE, F_T_EE):
    """The robot's own flange pose in the base frame: ``O_T_EE @ inv(F_T_EE)``.

    It doesn't depend on the end effector set in Desk, because Desk sets both factors.
    """
    return column_major(O_T_EE) @ np.linalg.inv(column_major(F_T_EE))


class RestDetector:
    """Collects robot samples (from any thread) and says whether the arm is at rest."""

    def __init__(self, dq_max=REST_DQ, seconds=REST_SECONDS, max_gap=MAX_SAMPLE_GAP,
                 max_q_spread=MAX_Q_SPREAD, maxlen=5000):
        self.dq_max, self.seconds, self.max_gap = dq_max, seconds, max_gap
        self.max_q_spread = max_q_spread
        self._samples = collections.deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def add(self, sample):
        with self._lock:
            self._samples.append(sample)

    def latest(self):
        with self._lock:
            return self._samples[-1] if self._samples else None

    def rest(self, now):
        """``(rest, reason)``. ``rest`` is a dict for the window ending at ``now``, or None."""
        with self._lock:
            window = [s for s in self._samples if now - self.seconds <= s.t <= now]
            older = [s for s in self._samples if s.t < now - self.seconds]
        if not window:
            return None, 'no robot state (is franka_control running?)'
        if now - window[-1].t > self.max_gap:
            return None, 'robot state is stale'
        times = [older[-1].t] if older else []
        times += [s.t for s in window]
        if times[0] > now - self.seconds + self.max_gap:
            return None, 'robot state started too recently'
        if max(np.diff(times + [now])) > self.max_gap:
            return None, 'gap in the robot state stream'
        q = np.array([s.q for s in window], dtype=np.float64)
        dq = np.abs(np.array([s.dq for s in window], dtype=np.float64)).max()
        spread = float((q.max(axis=0) - q.min(axis=0)).max())
        if dq >= self.dq_max or spread > self.max_q_spread:
            return None, 'moving (max |dq| {:.4f} rad/s)'.format(dq)
        last = window[-1]
        return {'q': np.median(q, axis=0), 'dq_max': float(dq), 'q_spread': spread,
                'samples': len(window), 'start': now - self.seconds, 'end': now,
                'flange': robot_flange(last.O_T_EE, last.F_T_EE),
                'mode': ROBOT_MODES.get(int(last.mode), str(last.mode))}, 'at rest'


def load_plan(path):
    """Planned stations from ``plan_stations.py`` output: a list of dicts (id, role, ...)."""
    return json.loads(Path(path).read_text())['stations']


class SessionWriter:
    """Writes a session folder in the format ``handeye/io.py`` reads, one station at a time.

    Each station is appended to ``stations.jsonl`` and flushed to disk at once, so a crash
    loses at most the station being saved. Re-opening a folder continues it, if the camera
    and setup match.
    """

    def __init__(self, folder, setup, camera, spec, notes='', capture=None):
        self.folder = Path(folder)
        self.serial = str(camera['serial'])
        meta_path = self.folder / 'session.yaml'
        if meta_path.exists():
            old = yaml.safe_load(meta_path.read_text())
            if old['setup'] != setup or str(old['camera']['serial']) != self.serial:
                raise ValueError('{} belongs to setup {} with camera {}; use a new folder'.format(
                    self.folder, old['setup'], old['camera']['serial']))
        else:
            (self.folder / 'images').mkdir(parents=True, exist_ok=True)
            (self.folder / 'depth').mkdir(exist_ok=True)
            meta = {'setup': setup, 'camera': camera, 'board': spec.as_dict(), 'notes': notes,
                    'capture': capture or {},
                    'created': dt.datetime.now().astimezone().isoformat(timespec='seconds')}
            meta_path.write_text(yaml.safe_dump(meta, sort_keys=False))
        self.stations = self._read()

    def _read(self):
        path = self.folder / 'stations.jsonl'
        if not path.exists():
            return []
        return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]

    def next_id(self):
        return max([s['id'] for s in self.stations], default=-1) + 1

    def add(self, frame, rest, holdout=False, extra=None):
        i = self.next_id()
        image = 'images/{:03d}_color.png'.format(i)
        if not cv.imwrite(str(self.folder / image), frame.color):
            raise IOError('cannot write ' + image)
        record = {'id': i, 'image': image}
        if frame.depth_mm is not None:
            depth = 'depth/{:03d}_depth.png'.format(i)
            if not cv.imwrite(str(self.folder / depth), frame.depth_mm.astype(np.uint16)):
                raise IOError('cannot write ' + depth)
            record['depth'] = depth
        record.update({
            'q': [float(x) for x in rest['q']],
            'serial': str(frame.serial),
            'holdout': bool(holdout),
            'time': dt.datetime.now().astimezone().isoformat(timespec='milliseconds'),
            'T_base_flange_robot': np.round(rest['flange'], 9).tolist(),
            'rest': {'dq_max': rest['dq_max'], 'q_spread': rest['q_spread'],
                     'samples': rest['samples'], 'robot_mode': rest['mode'],
                     'frame_age_s': round(float(rest['end'] - frame.t), 4)},
        })
        record.update(extra or {})
        with open(str(self.folder / 'stations.jsonl'), 'a') as f:
            f.write(json.dumps(record) + '\n')
            f.flush()
            os.fsync(f.fileno())
        self.stations.append(record)
        return record

    def undo(self):
        """Drop the last station. Its files move to ``discarded/``; nothing is deleted."""
        if not self.stations:
            return None
        last = self.stations.pop()
        bin_ = self.folder / 'discarded'
        bin_.mkdir(exist_ok=True)
        for key in ('image', 'depth'):
            if last.get(key) and (self.folder / last[key]).exists():
                shutil.move(str(self.folder / last[key]), str(bin_ / Path(last[key]).name))
        with open(str(bin_ / 'stations.jsonl'), 'a') as f:
            f.write(json.dumps(last) + '\n')
        text = ''.join(json.dumps(s) + '\n' for s in self.stations)
        (self.folder / 'stations.jsonl').write_text(text)
        return last


class BoardDetector(object):
    """Full ChArUco detection (OpenCV >= 4.7), or only the board's ArUco markers (older)."""

    def __init__(self, spec, full=None):
        self.spec = spec
        self.full = hasattr(cv.aruco, 'CharucoDetector') if full is None else full
        if self.full:
            self.charuco = cv.aruco.CharucoDetector(spec.board())
        else:
            self.dictionary = cv.aruco.getPredefinedDictionary(
                getattr(cv.aruco, 'DICT_' + spec.dictionary))
            n = spec.squares_x * spec.squares_y // 2  # markers sit in every other square
            self.ids = set(range(spec.first_id, spec.first_id + n))

    def markers(self, gray):
        """``(corners, ids)`` of this board's markers in a grey image."""
        if hasattr(cv.aruco, 'ArucoDetector'):
            corners, ids, _ = cv.aruco.ArucoDetector(self.dictionary).detectMarkers(gray)
        else:  # OpenCV < 4.7
            corners, ids, _ = cv.aruco.detectMarkers(
                gray, self.dictionary, parameters=cv.aruco.DetectorParameters_create())
        if ids is None:
            return [], np.zeros((0, 1), np.int32)
        keep = [i for i, x in enumerate(ids.ravel()) if int(x) in self.ids]
        return [corners[i] for i in keep], ids[keep].reshape(-1, 1)


def board_view(gray, spec, K, D, detector=None):
    """What the camera sees of the board: corners found, and pose numbers if the pose is usable.

    The numbers match the station targets of ``plan_stations.py``: distance to the board
    centre (m), tilt (deg) and the centre's place in the image (fractions of width and height).
    """
    detector = detector or BoardDetector(spec)
    if not detector.full:
        corners, ids = detector.markers(gray)
        return {'corners': None, 'markers': len(ids), 'pose': None, 'checked': False,
                'reason': '{} board markers seen; pose not checked (OpenCV {})'.format(
                    len(ids), cv.__version__),
                'observation': None, 'marker_corners': (corners, ids)}
    obs = hb.detect(gray, spec, detector.charuco)
    out = {'corners': 0 if obs is None else int(len(obs.ids)), 'pose': None, 'reason': None,
           'observation': obs, 'checked': True}
    if obs is None:
        out['reason'] = 'board not found'
        return out
    pose, reason = hb.board_pose(obs, K, D, min_corners=max(8, int(0.5 * spec.inner_corners)))
    if pose is None:
        out['reason'] = reason
        return out
    centre = pose.T[:3, :3] @ spec.centre + pose.T[:3, 3]
    uv = K @ (centre / centre[2])
    h, w = gray.shape[:2]
    out['pose'] = {'distance_m': float(np.linalg.norm(centre)),
                   'tilt_deg': float(hb.view_angle_deg(pose.T)),
                   'image_u': float(uv[0] / w), 'image_v': float(uv[1] / h),
                   'rms_px': float(pose.rms), 'ambiguity': float(pose.ambiguity)}
    return out


class Capturer:
    """Takes one station: the arm must be at rest before and after a fresh camera frame."""

    def __init__(self, robot, camera, writer, clock, spec, K, D):
        self.robot, self.camera, self.writer, self.clock = robot, camera, writer, clock
        self.spec, self.K, self.D = spec, np.asarray(K, float), np.asarray(D, float)
        self.detector = BoardDetector(spec)

    def capture(self, holdout=False, plan_station=None):
        """``(record, message)``; ``record`` is None if nothing was saved."""
        before, reason = self.robot.rest(self.clock())
        if before is None:
            return None, 'not saved: ' + reason
        frame = self.camera.next_frame()
        if frame.t < before['start']:
            return None, 'not saved: camera frame is older than the rest window'
        if str(frame.serial) != self.writer.serial:
            return None, 'not saved: frame from camera {}, expected {}'.format(
                frame.serial, self.writer.serial)
        after, reason = self.robot.rest(self.clock())
        if after is None:
            return None, 'not saved: the arm moved during the capture (' + reason + ')'
        if np.abs(after['q'] - before['q']).max() > MAX_Q_SPREAD:
            return None, 'not saved: the arm moved during the capture'
        if not frame.t <= after['end']:
            return None, 'not saved: camera clock ahead of the robot state'
        gray = cv.cvtColor(frame.color, cv.COLOR_BGR2GRAY)
        view = board_view(gray, self.spec, self.K, self.D, self.detector)
        extra = {'board': {k: view.get(k) for k in ('corners', 'markers', 'pose', 'reason',
                                                    'checked')}}
        if plan_station is not None:
            extra['plan'] = {'id': plan_station['id'], 'role': plan_station['role'],
                             'target': plan_station.get('target')}
        record = self.writer.add(frame, after, holdout=holdout, extra=extra)
        if not view['checked']:
            return record, 'saved station {} ({})'.format(record['id'], view['reason'])
        message = 'saved station {} ({} corners)'.format(record['id'], view['corners'])
        if view['pose'] is None:
            message += '; WARNING: the solver will reject it: ' + view['reason']
        return record, message


def preview(color, view, lines, scale=0.5, points_scale=None):
    """A smaller copy of ``color`` with the detected board and status text drawn on it.

    ``points_scale`` maps the view's pixels to the preview (default ``scale``: found in the
    full image). A view found in an image already shrunk by ``scale`` uses 1.
    """
    img = cv.resize(color, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    f = scale if points_scale is None else points_scale
    obs = view.get('observation')
    if obs is not None:
        cv.aruco.drawDetectedCornersCharuco(
            img, (obs.image_points * f).reshape(-1, 1, 2).astype(np.float32),
            obs.ids.reshape(-1, 1).astype(np.int32), (0, 255, 0))
    corners, ids = view.get('marker_corners') or ([], [])
    if len(ids):
        cv.aruco.drawDetectedMarkers(img, [np.asarray(c, np.float32) * f for c in corners], ids)
    y = 24
    for text, colour in lines:
        cv.putText(img, text, (10, y), cv.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv.LINE_AA)
        cv.putText(img, text, (10, y), cv.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1, cv.LINE_AA)
        y += 24
    return img
