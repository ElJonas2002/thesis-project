"""Session folders written by the capture tool, and calibration result files.

A session folder holds:

- ``session.yaml``: ``setup`` (eye_to_hand / eye_in_hand), ``camera`` (``serial``, ``role``,
  ``width``, ``height``, ``K`` 3x3, ``D``), ``board`` (a ``BoardSpec`` as a dict, with the
  measured sizes), and free-form ``notes``.
- ``stations.jsonl``: one JSON object per station: ``id``, ``image`` (lossless colour, path
  relative to the folder), optional ``depth`` (16-bit PNG, millimetres, aligned to colour),
  ``q`` (7 joint angles, rad), ``serial`` (camera serial seen at capture), optional
  ``holdout`` (bool), optional ``time``, optional ``T_base_flange_robot`` (4x4, the robot's
  own flange pose at capture, ``O_T_EE @ inv(F_T_EE)``; used to check the kinematics). Other
  keys are kept for the record and ignored here.
"""
from dataclasses import dataclass
import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from . import geometry as g
from .board import BoardSpec


@dataclass
class Station:
    id: int
    image: Path
    q: np.ndarray
    serial: str
    holdout: bool = False
    depth: Path = None
    time: str = None
    robot_flange: np.ndarray = None


@dataclass
class Session:
    folder: Path
    setup: str
    serial: str
    role: str
    size: tuple
    K: np.ndarray
    D: np.ndarray
    board: BoardSpec
    stations: list
    notes: str = ''


def load_session(folder):
    folder = Path(folder)
    meta = yaml.safe_load((folder / 'session.yaml').read_text())
    cam = meta['camera']
    stations = []
    for line in (folder / 'stations.jsonl').read_text().splitlines():
        if not line.strip():
            continue
        s = json.loads(line)
        stations.append(Station(int(s['id']), folder / s['image'], np.asarray(s['q'], float),
                                str(s['serial']), bool(s.get('holdout', False)),
                                folder / s['depth'] if s.get('depth') else None, s.get('time'),
                                np.asarray(s['T_base_flange_robot'], float).reshape(4, 4)
                                if s.get('T_base_flange_robot') is not None else None))
    return Session(folder, meta['setup'], str(cam['serial']), cam.get('role', ''),
                   (int(cam['width']), int(cam['height'])),
                   np.asarray(cam['K'], float).reshape(3, 3), np.asarray(cam['D'], float).ravel(),
                   BoardSpec(**meta['board']), stations, meta.get('notes', ''))


def digest(paths):
    """SHA-256 over the given files, in order: identifies the exact data a result came from."""
    h = hashlib.sha256()
    for p in paths:
        h.update(Path(p).read_bytes())
    return h.hexdigest()


def transform_record(T, parent, child):
    return {
        'parent': parent,
        'child': child,
        'matrix': np.round(T, 9).tolist(),
        'translation_m': np.round(T[:3, 3], 9).tolist(),
        'quaternion_xyzw': np.round(g.quaternion(T), 9).tolist(),
    }


def save_calibration(path, record):
    record = dict(record)
    record.setdefault('created', dt.datetime.now().astimezone().isoformat(timespec='seconds'))
    record.setdefault('convention', 'T_parent_child maps child coordinates into the parent '
                                    'frame. Camera frame: OpenCV optical (x right, y down, '
                                    'z forward), centred on the colour sensor.')
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(yaml.safe_dump(record, sort_keys=False))


def load_transform(path, key):
    """The 4x4 matrix stored under ``key`` of a calibration file."""
    return np.asarray(yaml.safe_load(Path(path).read_text())[key]['matrix'], float)
