# Camera calibration (head and wrist)

## Setup

The tools use their own environment, because the project `.venv` has OpenCV 5.0. Its Python bindings lack the hand-eye solvers. Unset `PYTHONPATH`, or the ROS packages leak in.

```sh
cd scripts/calibration
python3 -m venv .venv
env -u PYTHONPATH .venv/bin/pip install -r requirements.txt
env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests
```

Read the [stations plan](scripts/calibration/STATION_PLAN.html) for more details aboout the calibration process.

## Commands

| Command | Does |
|---|---|
| `make_board.py` | Writes the printable flange board to `boards/`: an SVG in exact millimetres and its spec as YAML |
| `predict_accuracy.py --setup eye_to_hand` | Predicts the error for a board, station count and noise (synthetic) |
| `plan_stations.py` | Writes the recommended stations for W9.2–W9.4: `stations/*.json` and the figures page `STATION_PLAN.html` (about 6 minutes) |
| `solve_stations.py SESSION_DIR` | Calibrates one camera from a capture session; writes `result/calibration.yaml` and a report |

Prefix each command with `env -u PYTHONPATH .venv/bin/python`.

## Boards

| Use | Board | IDs |
|---|---|---|
| Flange | 6 × 4 squares, 30 mm squares, 22.5 mm markers, `DICT_4X4_100`, new layout | 50–61 |
| Table | 11 × 8 squares, 24 mm squares, 18 mm markers, `DICT_4X4_50`, legacy layout | 0–43 |

The IDs don't overlap, so neither detector picks up the other board.

**Printing the flange board:**
1. Print the SVG at 100 % ("actual size") and check the 100 mm scale bar.
2. Glue the print flat on a rigid plate.
3. Measure 5 squares with calipers and enter the measured size in the session's `board` entry. A 1 % scale error gives a 1 % translation error.

## Session folder (written by the capture tool)

- `session.yaml`:
  - `setup`: `eye_to_hand` or `eye_in_hand`;
  - `camera`: `serial`, `role`, `width`, `height`, `K`, `D`;
  - `board`: the spec, with the measured sizes.
- `stations.jsonl`: one line per station:
  - `id`;
  - `image`: lossless PNG;
  - `depth` (optional): 16-bit PNG in mm, aligned to colour;
  - `q`: 7 joint angles in rad;
  - `serial`;
  - `holdout` (optional);
  - `T_base_flange_robot` (optional): the robot's own flange pose; the solver checks its kinematics against it (gate `fk_matches_robot`: 1 mm, 0.1°);
  - other keys (rest check, board seen, planned station): for the record only.

`solve_stations.py` stops with exit code 2 if any station's serial differs from the session's.

## Conventions

- `T_a_b` maps points in frame `b` into frame `a`.
- The camera frame is the OpenCV optical frame: x right, y down, z forward.
- The base is `panda_link0`; the flange is `panda_link8`, 0.107 m along link 7's z axis.
- The flange pose is computed from the joint angles with Franka's nominal DH model (`handeye/franka.py`). This matches the recorder's own TCP poses exactly.
