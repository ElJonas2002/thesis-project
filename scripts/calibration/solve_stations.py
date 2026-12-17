#!/usr/bin/env python3
"""Calibrate one camera from a session folder (see handeye/io.py for the format).

    env -u PYTHONPATH .venv/bin/python solve_stations.py SESSION_DIR [--out OUT_DIR]

Writes ``calibration.yaml`` (the result), ``report.json`` and ``report.md`` to OUT_DIR
(default: SESSION_DIR/result). Exit code 0 = all single-session gates pass, 1 = a gate
failed, 2 = the data cannot be used (for example a camera serial mismatch).
"""
import argparse
import json
from pathlib import Path
import platform
import sys

import cv2 as cv
import numpy as np
import scipy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from handeye import board as hb  # noqa: E402
from handeye import io, metrics, solve  # noqa: E402
from handeye import franka  # noqa: E402
from handeye import geometry as g  # noqa: E402

FRAMES = {
    solve.EYE_TO_HAND: (('T_base_cam', 'panda_link0', '{role}_color_optical'),
                        ('T_flange_board', 'panda_link8', 'board')),
    solve.EYE_IN_HAND: (('T_flange_cam', 'panda_link8', '{role}_color_optical'),
                        ('T_base_board', 'panda_link0', 'board')),
}
# Plan PLAN-DSQ-06 section 5, single-session gates.
GATES = {
    solve.EYE_TO_HAND: {'holdout_rms_px': 1.5, 'corner_median_mm': 3.0, 'corner_p95_mm': 6.0},
    solve.EYE_IN_HAND: {'holdout_rms_px': 1.5, 'corner_median_mm': 2.0, 'corner_p95_mm': 4.0},
}
MAX_DEPTH_ERROR = 0.01
MIN_SPAN_DEG = 30.0
MIN_FIT_STATIONS = 8
# The toolkit's kinematics against the robot's own flange pose, when the capture saved it.
# Both use the measured joint angles, so a larger gap means wrong joint data, not noise.
MAX_FK_GAP = (1e-3, 0.1)  # m, deg


class DataError(Exception):
    pass


def depth_ratio(T_cam_board, obs, depth_m, K, D, min_valid=10):
    """Median ``sensor depth / PnP depth - 1`` at the detected corners, or None."""
    pts = obs.object_points @ T_cam_board[:3, :3].T + T_cam_board[:3, 3]
    uv = np.round(obs.image_points).astype(int)
    h, w = depth_m.shape
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    sensed = np.zeros(len(pts))
    sensed[ok] = depth_m[uv[ok, 1], uv[ok, 0]]
    valid = ok & (sensed > 0) & (pts[:, 2] > 0)
    if valid.sum() < min_valid:
        return None
    return float(np.median(sensed[valid] / pts[valid, 2]) - 1.0)


def load_stations(session):
    bad = [s.id for s in session.stations if s.serial != session.serial]
    if bad:
        raise DataError(f'stations {bad} were taken with another camera than {session.serial} '
                        '(serial mismatch: check the camera roles before solving)')
    if session.setup not in solve.SETUPS:
        raise DataError(f'unknown setup {session.setup!r}')
    detector = cv.aruco.CharucoDetector(session.board.board())
    accepted, rejected = [], {}
    for s in session.stations:
        gray = cv.imread(str(s.image), cv.IMREAD_GRAYSCALE)
        if gray is None:
            raise DataError(f'cannot read {s.image}')
        if (gray.shape[1], gray.shape[0]) != tuple(session.size):
            raise DataError(f'{s.image.name} is {gray.shape[1]}x{gray.shape[0]}, but the '
                            f'intrinsics are for {session.size[0]}x{session.size[1]}')
        obs = hb.detect(gray, session.board, detector)
        pose, reason = hb.board_pose(obs, session.K, session.D,
                                     min_corners=max(8, int(0.5 * session.board.inner_corners)))
        if pose is None:
            rejected[s.id] = reason
            continue
        accepted.append((s, obs, pose))
    return accepted, rejected


def split(accepted):
    flagged = [a for a in accepted if a[0].holdout]
    if flagged:
        return [a for a in accepted if not a[0].holdout], flagged
    return ([a for i, a in enumerate(accepted) if i % 5 != 4],
            [a for i, a in enumerate(accepted) if i % 5 == 4])


def fk_gap(stations):
    """Largest gap (mm, deg) between our flange pose and the robot's, or None."""
    gaps = [g.difference(franka.flange(s.q), s.robot_flange)
            for s in stations if s.robot_flange is not None]
    if not gaps:
        return None
    return {'stations': len(gaps), 'max_mm': 1000.0 * max(d for d, _ in gaps),
            'max_deg': max(r for _, r in gaps)}


def drift(station_rms):
    """Mean residual of the last third over the first third: > 1.5 hints at a slipping board."""
    n = len(station_rms) // 3
    if n < 2:
        return None
    return float(np.mean(station_rms[-n:]) / max(np.mean(station_rms[:n]), 1e-9))


def run(session_dir, out_dir=None):
    session = io.load_session(session_dir)
    accepted, rejected = load_stations(session)
    fit, hold = split(accepted)
    if len(fit) < MIN_FIT_STATIONS:
        raise DataError(f'only {len(fit)} usable fit stations (need {MIN_FIT_STATIONS}); '
                        f'rejected: {rejected}')
    K, D = session.K, session.D
    A_fit = np.array([franka.flange(s.q) for s, _, _ in fit])
    sol = solve.solve(session.setup, A_fit, [o for _, o, _ in fit], [p.T for _, _, p in fit], K, D)

    report = {
        'session': str(Path(session_dir).resolve()),
        'setup': session.setup, 'camera_serial': session.serial, 'role': session.role,
        'stations': {'total': len(session.stations), 'fit': len(fit), 'holdout': len(hold),
                     'rejected': rejected},
        'fit_rms_px': sol.rms_px, 'start_method': sol.start_method,
        'station_rms_px': dict(zip([s.id for s, _, _ in fit], sol.station_rms_px)),
        'residual_drift_ratio': drift(sol.station_rms_px),
        'std_1sigma': sol.std,
        'solver_spread': metrics.solver_spread(sol),
        'rotation_span_deg': metrics.rotation_span_deg(A_fit),
    }
    if hold:
        A_hold = np.array([franka.flange(s.q) for s, _, _ in hold])
        report['holdout'] = metrics.held_out(sol, A_hold, [o for _, o, _ in hold],
                                             [p.T for _, _, p in hold], K, D)
    ratios = []
    for s, o, p in accepted:
        if s.depth is not None and s.depth.exists():
            depth = cv.imread(str(s.depth), cv.IMREAD_UNCHANGED)
            if depth is not None:
                r = depth_ratio(p.T, o, depth.astype(np.float64) / 1000.0, K, D)
                if r is not None:
                    ratios.append(r)
    report['depth_ratio_median'] = float(np.median(ratios)) if ratios else None
    report['fk_vs_robot'] = fk_gap(session.stations)

    gate = GATES[session.setup]
    checks = {
        'holdout_present': bool(hold),
        'rotation_span_2_axes_ge_30deg': sum(x >= MIN_SPAN_DEG for x in report['rotation_span_deg']) >= 2,
    }
    if hold:
        h = report['holdout']
        checks['holdout_rms_px'] = h['rms_px'] <= gate['holdout_rms_px']
        checks['corner_median_mm'] = h['corner_error_median_mm'] <= gate['corner_median_mm']
        checks['corner_p95_mm'] = h['corner_error_p95_mm'] <= gate['corner_p95_mm']
    if report['fk_vs_robot']:
        checks['fk_matches_robot'] = (report['fk_vs_robot']['max_mm'] <= 1000.0 * MAX_FK_GAP[0]
                                      and report['fk_vs_robot']['max_deg'] <= MAX_FK_GAP[1])
    if ratios:
        checks['depth_within_1pct'] = abs(report['depth_ratio_median']) <= MAX_DEPTH_ERROR
    report['gates'] = {'limits': gate, 'passed': checks, 'all_passed': all(checks.values())}

    (cam_key, cam_parent, cam_child), (b_key, b_parent, b_child) = FRAMES[session.setup]
    cam_child = cam_child.format(role=session.role or 'camera')
    images = [s.image for s in session.stations]
    record = {
        cam_key: io.transform_record(sol.camera, cam_parent, cam_child),
        b_key: io.transform_record(sol.board, b_parent, b_child),
        'camera': {'serial': session.serial, 'role': session.role, 'width': session.size[0],
                   'height': session.size[1], 'K': K.tolist(), 'D': D.tolist()},
        'board': session.board.as_dict(),
        'robot_model': 'Franka Panda nominal DH (Craig), flange d = 0.107 m',
        'fit': {'stations': len(fit), 'rms_px': sol.rms_px, 'std_1sigma': sol.std},
        'gates_all_passed': report['gates']['all_passed'],
        'data_sha256': io.digest(images + [Path(session_dir) / 'stations.jsonl']),
        'software': {'python': platform.python_version(), 'opencv': cv.__version__,
                     'numpy': np.__version__, 'scipy': scipy.__version__},
    }
    out = Path(out_dir) if out_dir else Path(session_dir) / 'result'
    out.mkdir(parents=True, exist_ok=True)
    io.save_calibration(out / 'calibration.yaml', record)
    (out / 'report.json').write_text(json.dumps(report, indent=2, default=str))
    (out / 'report.md').write_text(markdown(report, record, cam_key))
    return report, record


def markdown(report, record, cam_key):
    t = record[cam_key]['translation_m']
    lines = [f"# Calibration report: {report['role']} camera ({report['camera_serial']})", '',
             f"- Setup: {report['setup']}; stations: {report['stations']}",
             f"- `{cam_key}` translation (m): {[round(x, 5) for x in t]}",
             f"- Fit RMS: {report['fit_rms_px']:.3f} px; start: {report['start_method']}; "
             f"1-sigma: {report['std_1sigma']}",
             f"- Rotation span (deg): {[round(x, 1) for x in report['rotation_span_deg']]}",
             f"- Residual drift ratio (last / first third): {report['residual_drift_ratio']}",
             f"- Held out: {report.get('holdout')}",
             f"- Depth ratio (median sensor / PnP - 1): {report['depth_ratio_median']}",
             f"- Our kinematics vs the robot's flange pose: {report['fk_vs_robot']}",
             f"- Solver spread (closed-form, report only): {report['solver_spread']}",
             '', '## Gates', '']
    lines += [f'- {k}: {"PASS" if v else "FAIL"}' for k, v in report['gates']['passed'].items()]
    lines += ['', f"**All single-session gates passed: {report['gates']['all_passed']}**",
              '', 'Repeatability (second session) and the cross-check are separate steps.', '']
    return '\n'.join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('session_dir')
    ap.add_argument('--out')
    args = ap.parse_args(argv)
    try:
        report, _ = run(args.session_dir, args.out)
    except DataError as e:
        print(f'DATA ERROR: {e}', file=sys.stderr)
        return 2
    print(json.dumps(report['gates'], indent=2))
    return 0 if report['gates']['all_passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
