#!/usr/bin/env python3
"""Write a printable ChArUco board (SVG, exact millimetres) and its spec (YAML).

    env -u PYTHONPATH .venv/bin/python make_board.py [--out boards/] [--squares 7x5]
        [--square-mm 22] [--marker-mm 16] [--dictionary 4X4_100] [--first-id 50]

Defaults give the flange board of plan PLAN-DSQ-06. Print the SVG at 100 % ("actual size"),
check the 100 mm scale bar, glue the print flat on a rigid plate, then measure 5 squares
with calipers and put the measured sizes in the session's board spec.
"""
import argparse
from pathlib import Path
import sys

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from handeye.board import FLANGE_BOARD, BoardSpec, board_svg  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    d = FLANGE_BOARD
    ap.add_argument('--out', default=str(Path(__file__).resolve().parent / 'boards'))
    ap.add_argument('--squares', default=f'{d.squares_x}x{d.squares_y}')
    ap.add_argument('--square-mm', type=float, default=d.square_m * 1e3)
    ap.add_argument('--marker-mm', type=float, default=d.marker_m * 1e3)
    ap.add_argument('--dictionary', default=d.dictionary)
    ap.add_argument('--first-id', type=int, default=d.first_id)
    ap.add_argument('--legacy', action='store_true', help='pre-4.6 layout (calib.io boards)')
    args = ap.parse_args(argv)
    sx, sy = (int(v) for v in args.squares.lower().split('x'))
    spec = BoardSpec(sx, sy, args.square_mm / 1e3, args.marker_mm / 1e3, args.dictionary,
                     args.legacy, args.first_id)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = (f'charuco_{sx}x{sy}_{args.square_mm:g}mm_{args.marker_mm:g}mm_'
            f'{args.dictionary}_id{args.first_id}')
    (out / f'{name}.svg').write_text(board_svg(spec))
    (out / f'{name}.yaml').write_text(yaml.safe_dump(spec.as_dict(), sort_keys=False))
    w, h = spec.size_m
    print(f'{out / name}.svg: {w * 1e3:g} x {h * 1e3:g} mm board, '
          f'{spec.inner_corners} inner corners, {len(spec.board().getIds())} markers')
    return 0


if __name__ == '__main__':
    sys.exit(main())
