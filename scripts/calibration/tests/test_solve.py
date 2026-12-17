"""Solvers on synthetic stations with known answers (plan W9.1 acceptance)."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from handeye import geometry as g, metrics, solve, synthetic
from handeye.board import FLANGE_BOARD, TABLE_BOARD

CASES = [(solve.EYE_TO_HAND, FLANGE_BOARD), (solve.EYE_IN_HAND, TABLE_BOARD)]


def _solve(d):
    return solve.solve(d.setup, d.T_base_flange, d.observations, d.board_poses, d.K, d.D)


@pytest.mark.parametrize('setup, spec', CASES)
def test_noise_free_exact_for_every_method(setup, spec):
    d = synthetic.make_dataset(setup, spec, 15, pixel_noise=0.0, robot_t_noise=0.0,
                               robot_r_noise_deg=0.0, seed=3)
    sol = _solve(d)
    for name, (P, Q) in sol.closed_form.items():
        cam, brd = solve.outputs(setup, P, Q)
        dt, dr = g.difference(cam, d.T_camera_true)
        assert dt < 1e-3 and dr < 0.1, name  # plan: 1 mm, 0.1 deg
        dt, dr = g.difference(brd, d.T_board_true)
        assert dt < 1e-3 and dr < 0.1, name
    dt, dr = g.difference(sol.camera, d.T_camera_true)
    assert dt < 1e-6 and dr < 1e-4 and sol.rms_px < 1e-3


@pytest.mark.parametrize('setup, spec', CASES)
@pytest.mark.parametrize('seed', [0, 1, 2])
def test_noisy_within_plan_limits(setup, spec, seed):
    """0.3 px corner noise, 0.1 mm and 0.01 deg robot noise: within 3 mm and 0.3 deg."""
    d = synthetic.make_dataset(setup, spec, 25, pixel_noise=0.3, seed=seed)
    sol = _solve(d)
    dt, dr = g.difference(sol.camera, d.T_camera_true)
    assert dt < 3e-3 and dr < 0.3
    assert sol.rms_px < 1.0
    assert sol.std['translation_mm'] < 3.0


def test_refinement_beats_closed_form_eye_to_hand():
    """Why the refinement exists: closed-form eye-to-hand results are several mm off."""
    errs_refined, errs_best_closed = [], []
    for seed in range(5):
        d = synthetic.make_dataset(solve.EYE_TO_HAND, FLANGE_BOARD, 25, seed=seed)
        sol = _solve(d)
        errs_refined.append(g.difference(sol.camera, d.T_camera_true)[0])
        errs_best_closed.append(min(g.difference(solve.outputs(sol.setup, P, Q)[0],
                                                 d.T_camera_true)[0]
                                    for P, Q in sol.closed_form.values()))
    assert np.median(errs_refined) < 0.5 * np.median(errs_best_closed)


@pytest.mark.parametrize('setup, spec', CASES)
def test_inverted_robot_poses_are_caught(setup, spec):
    """Feeding T_flange_base instead of T_base_flange cannot fit the corners."""
    d = synthetic.make_dataset(setup, spec, 15, seed=4)
    bad = np.array([g.invert(a) for a in d.T_base_flange])
    sol = solve.solve(setup, bad, d.observations, d.board_poses, d.K, d.D)
    assert sol.rms_px > 5.0


@pytest.mark.parametrize('setup, spec', CASES)
def test_wrong_setup_is_caught(setup, spec):
    """Eye-to-hand data solved as eye-in-hand (or the reverse) cannot fit the corners."""
    d = synthetic.make_dataset(setup, spec, 15, seed=5)
    other = solve.EYE_IN_HAND if setup == solve.EYE_TO_HAND else solve.EYE_TO_HAND
    sol = solve.solve(other, d.T_base_flange, d.observations, d.board_poses, d.K, d.D)
    assert sol.rms_px > 5.0


def test_mismatched_stations_are_caught():
    """Robot poses shifted by one station (a pairing bug) cannot fit the corners."""
    d = synthetic.make_dataset(solve.EYE_TO_HAND, FLANGE_BOARD, 15, seed=6)
    sol = solve.solve(d.setup, np.roll(d.T_base_flange, 1, axis=0), d.observations,
                      d.board_poses, d.K, d.D)
    assert sol.rms_px > 5.0


def test_needs_three_stations():
    d = synthetic.make_dataset(solve.EYE_IN_HAND, TABLE_BOARD, 3, seed=7)
    with pytest.raises(ValueError):
        solve.closed_form(solve.robot_terms(d.setup, d.T_base_flange[:2]), d.board_poses[:2])


def test_unknown_setup():
    with pytest.raises(ValueError):
        solve.robot_terms('eye_on_hand', np.eye(4)[None])


def test_held_out_and_spread():
    d = synthetic.make_dataset(solve.EYE_IN_HAND, TABLE_BOARD, 25, seed=8)
    sol = solve.solve(d.setup, d.T_base_flange[:20], d.observations[:20], d.board_poses[:20],
                      d.K, d.D)
    h = metrics.held_out(sol, d.T_base_flange[20:], d.observations[20:], d.board_poses[20:],
                         d.K, d.D)
    assert h['stations'] == 5 and h['rms_px'] < 1.0 and h['corner_error_median_mm'] < 2.0
    spread = metrics.solver_spread(sol)
    assert spread['translation_mm'] >= 0.0 and len(spread['translation_pair']) == 2


def test_rotation_span():
    Ts = [g.make_transform(Rotation.from_euler('xyz', (a, b, 0), degrees=True).as_matrix(),
                           np.zeros(3))
          for a in (-20, 0, 20) for b in (-10, 10)]
    span = metrics.rotation_span_deg(np.array(Ts))
    assert span[0] == pytest.approx(40.0, abs=1.0) and span[1] == pytest.approx(20.0, abs=1.0)
    assert span[2] < 5.0  # rotations about x and y do not commute: a small third axis
