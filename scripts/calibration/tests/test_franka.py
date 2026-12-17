"""Forward kinematics: known pose, the recorder's own TCP poses, and the Genesis MJCF chain."""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from handeye import franka, geometry as g

REPO = Path(__file__).resolve().parents[3]
MJCF = REPO / 'simulation/robots/franka_emika_panda/panda.xml'
EPISODES = sorted((REPO / 'vla_training').glob('*.hdf5'))


def test_zero_pose_flange():
    """At q = 0 the arm is straight up: flange at x = 0.088, z = 0.333 + 0.316 + 0.384 - 0.107."""
    T = franka.flange(np.zeros(7))
    np.testing.assert_allclose(T[:3, 3], (0.088, 0.0, 0.926), atol=1e-12)
    np.testing.assert_allclose(T[:3, 2], (0.0, 0.0, -1.0), atol=1e-12)  # flange points down


def test_rejects_wrong_joint_count():
    with pytest.raises(ValueError):
        franka.flange(np.zeros(6))


@pytest.mark.skipif(not EPISODES, reason='no teleop episode in vla_training/')
def test_matches_recorded_tcp():
    h5py = pytest.importorskip('h5py')
    with h5py.File(EPISODES[0], 'r') as f:
        d = f['data/demo_0']
        q, pos, ori = d['obs/joint_states'][:], d['obs/ee_pos'][:], d['obs/ee_ori'][:]
    for i in range(0, len(q), 10):
        T = franka.tcp(q[i])
        assert np.linalg.norm(T[:3, 3] - pos[i]) < 1e-6
        R = Rotation.from_rotvec(ori[i]).as_matrix()
        assert g.rotation_angle_deg(R.T @ T[:3, :3]) < 1e-4


def _mjcf_link7(root, q):
    """Pose of MJCF body link7 for joint angles q (hinges about local z, as in the file)."""
    T = np.eye(4)
    body = root.find(".//body[@name='link0']")
    for i in range(1, 8):
        body = body.find(f"body[@name='link{i}']")
        pos = np.array([float(v) for v in body.get('pos', '0 0 0').split()])
        w, x, y, z = (float(v) for v in body.get('quat', '1 0 0 0').split())
        R = Rotation.from_quat((x, y, z, w)).as_matrix()  # MJCF normalises the quaternion
        T = T @ g.make_transform(R, pos) @ g.make_transform(
            Rotation.from_euler('z', q[i - 1]).as_matrix(), np.zeros(3))
    return T, body


@pytest.mark.skipif(not MJCF.exists(), reason='Genesis MJCF not found')
def test_mjcf_matches_dh():
    """The Genesis robot model has the same flange as the DH model, so W9.6 can attach to it."""
    root = ET.parse(MJCF).getroot()
    rng = np.random.default_rng(0)
    for _ in range(20):
        q = rng.uniform(franka.Q_MIN, franka.Q_MAX)
        T7, link7 = _mjcf_link7(root, q)
        hand = link7.find("body[@name='hand']")
        assert [float(v) for v in hand.get('pos').split()] == [0.0, 0.0, franka.FLANGE_D]
        dt, dr = g.difference(T7 @ franka.T_LINK7_FLANGE, franka.flange(q))
        assert dt < 1e-6 and dr < 1e-4
