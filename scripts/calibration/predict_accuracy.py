#!/usr/bin/env python3
"""Predict the calibration error for a board, station count and noise (synthetic, Monte Carlo).

    env -u PYTHONPATH .venv/bin/python predict_accuracy.py --setup eye_to_hand \
        [--squares 7x5 --square-mm 22 --marker-mm 16] [--stations 25] [--trials 20]

The geometry (camera and board placement) is plausible, not measured: use the output to
compare options, not as a promise of the real accuracy.
"""
import argparse
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from handeye import geometry as g  # noqa: E402
from handeye import solve, synthetic  # noqa: E402
from handeye.board import FLANGE_BOARD, TABLE_BOARD  # noqa: E402


def predict(setup, spec, stations=25, trials=20, pixel_noise=0.3, robot_t_noise=1e-4,
            robot_r_noise_deg=0.01, max_tilt_deg=40.0):
    errors = []
    for seed in range(trials):
        d = synthetic.make_dataset(setup, spec, stations, pixel_noise, robot_t_noise,
                                   robot_r_noise_deg, max_tilt_deg, seed=seed)
        sol = solve.solve(setup, d.T_base_flange, d.observations, d.board_poses, d.K, d.D)
        errors.append(g.difference(sol.camera, d.T_camera_true))
    e = np.array(errors)
    return {'translation_mm_median': float(np.median(e[:, 0]) * 1e3),
            'translation_mm_p90': float(np.percentile(e[:, 0], 90) * 1e3),
            'rotation_deg_median': float(np.median(e[:, 1])),
            'rotation_deg_p90': float(np.percentile(e[:, 1], 90))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('--setup', choices=solve.SETUPS, default=solve.EYE_TO_HAND)
    ap.add_argument('--squares')
    ap.add_argument('--square-mm', type=float)
    ap.add_argument('--marker-mm', type=float)
    ap.add_argument('--stations', type=int, default=25)
    ap.add_argument('--trials', type=int, default=20)
    ap.add_argument('--pixel-noise', type=float, default=0.3)
    ap.add_argument('--max-tilt-deg', type=float, default=40.0)
    args = ap.parse_args(argv)
    spec = FLANGE_BOARD if args.setup == solve.EYE_TO_HAND else TABLE_BOARD
    if args.squares:
        sx, sy = (int(v) for v in args.squares.lower().split('x'))
        spec = replace(spec, squares_x=sx, squares_y=sy)
    if args.square_mm:
        spec = replace(spec, square_m=args.square_mm / 1e3)
    if args.marker_mm:
        spec = replace(spec, marker_m=args.marker_mm / 1e3)
    result = predict(args.setup, spec, args.stations, args.trials, args.pixel_noise,
                     max_tilt_deg=args.max_tilt_deg)
    print(f'{args.setup}, board {spec.squares_x}x{spec.squares_y} @ {spec.square_m * 1e3:g} mm, '
          f'{args.stations} stations, {args.trials} trials:')
    for k, v in result.items():
        print(f'  {k}: {v:.3f}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
