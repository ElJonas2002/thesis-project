# O1 regression evidence (W1.3, PLAN-DSQ-02)

- **Baseline:** `bd97680` (dsqvla as committed in W1.0). **New code:** `631db67` (after the 16 W1.2 commits listed in [DSQVLA_REVIEW.md](../../DSQVLA_REVIEW.md#w12-status)).
- **Machine:** this workstation, one 12 GB GPU (74 MiB in use before each GPU run). Total GPU time: 4 golden runs, about 2 min each (about 8 min).
- All commands run from the repository root unless a `cd` is shown.

## Results

| Check | Result | File |
|---|---|---|
| 1. Full test suite | **59 passed, 0 skipped** (baseline: 40 passed) | [tests.txt](tests.txt) |
| 2. flake8, 120 columns, complexity ≤ 10 | **clean** (exit code 0). Baseline: 16 findings, including 3 functions over complexity 10 | [flake8.txt](flake8.txt) |
| 3. Golden replay of the perception path | **PASS**: on all 33 saved frames the object count, primitive count and selected-object fields are equal; every superquadric parameter is within 2× the measured baseline noise | [golden_compare.txt](golden_compare.txt) |
| 4. VLM-path replay | **PASS** on both `bd97680` and `631db67`; the transcripts are identical (4 tasks, 5 boxes, 66 check verdicts, 4 "Task complete") | [vlm_replay_bd97680.txt](vlm_replay_bd97680.txt), [vlm_replay_new.txt](vlm_replay_new.txt) |

**Test count:**
- 40 baseline tests.
- 13 new tests up to `d922b63`, making 53. An earlier progress message said 54; that was a miscount.
- 6 new tests for S1 (2), S2 (1), S4 (2, parametrised) and S7 (1), making **59**.

## 1. Tests

```bash
env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=$PWD .venv/bin/python -m pytest -v -rs -p no:cacheprovider dsqvla/tests
```

## 2. Lint

```bash
.venv/bin/python -m flake8 --max-line-length 120 --max-complexity 10 dsqvla
```

## 3. Golden replay (GPU, VLM off)

- **Input:**
  - recording `logs/dsqvla/20261130_153437/camera.db3` (818 frames, a static scene with a hand moving the arm);
  - one fixed box on the black mug, `--bbox 260 240 355 355` (it stays still for the whole recording);
  - `--no-window`.
- **Saving:** [golden_driver.py](golden_driver.py) runs `dsqvla.inference.main()` unchanged and saves every 25th frame (33 frames).
- **Comparison:** [compare_golden.py](compare_golden.py) checks:
  - object count and primitive count (`superquadrics.npz`);
  - all 20 superquadric fields;
  - `validity`, `instance_label`, `mask_area_px`, `n_points` and `box_xyxy_px` from `selected_object.json`.
- **Pass rule:** fixed **before** the new code was run. Counts and selected-object fields must match wherever the two baseline runs agree. Each parameter must be within `NOISE_FACTOR = 2` × the largest baseline-vs-baseline difference, measured against the closer baseline run. Two runs give only a rough noise estimate, hence the factor.
- **Measured noise:** the largest is 6.3e-4 (`bend_k_x`, 1/m). Positions agree to about 3e-6 m.
- **New vs. closer baseline:** within the rule on every field. The raw largest difference against base 1 is 7.1e-4 (`bend_k_y`).
- **Not compared:** `task_id`/`target_id`, which S7 changed on purpose. The new run writes `manual`/`manual/target-1` where the baseline wrote `d0`/`d0/target-1`.

```bash
R=$PWD
# Baseline tree: REPO_ROOT is derived from the file location, so link the untracked assets into it.
mkdir -p /tmp/e1_o1/base && git archive bd97680 dsqvla | tar -x -C /tmp/e1_o1/base
for d in models superflex weights logs; do ln -sfn $R/$d /tmp/e1_o1/base/$d; done
cd /tmp/e1_o1   # ninja for the SuperFlex extension comes from .venv/bin, as in inference.sh
run() {  # run <code root> <output root>
  env -u PYTHONPATH PATH=$R/.venv/bin:$PATH PYTHONPATH=$1 $R/.venv/bin/python \
    $R/code_review/evidence/O1/golden_driver.py 25 --bag $R/logs/dsqvla/20261130_153437/camera.db3 \
    --bbox 260 240 355 355 --no-window --set logging.root=$2
}
run /tmp/e1_o1/base /tmp/e1_o1/runs/base1
run /tmp/e1_o1/base /tmp/e1_o1/runs/base2
run $R /tmp/e1_o1/runs/new2
$R/.venv/bin/python $R/code_review/evidence/O1/compare_golden.py runs/base1/*/ runs/base2/*/ runs/new2/*/
```

- **Run logs:** [golden_base1_run.log](golden_base1_run.log), [golden_base2_run.log](golden_base2_run.log), [golden_new_run.log](golden_new_run.log). All three log the same calibration hash `10da4d2f…`, which confirms that the `device_serial` refactor keeps the hash input.
- **Intermediate run:** at `1eebe5d`, before S1–S7, the new code also passed the same comparison.

## 4. VLM-path replay (no GPU, no VLM server)

[`dsqvla/tests/test_vlm_replay.py`](../../../dsqvla/tests/test_vlm_replay.py) is part of the suite.

- **What it replays:** the 75 replies recorded in `logs/dsqvla/20261202_163252/run.log` (4 plans, 5 boxes, 66 step checks). An `httpx.MockTransport` stands in for the OpenAI-compatible server and returns them in order to `SQPerceptionSystem`'s task loop.
- **How it drives the loop:**
  - it types each task;
  - it asks for a step check every other frame, with `planner.check_every_s=0`, so the timing is deterministic;
  - it waits for the VLM thread after each frame.
- **What it asserts:**
  - the request order (decompose, locate, check);
  - the Plan / Step / "VLM check" / "Task complete" lines are exactly those of the recorded log;
  - the 5 pixel boxes are the expected ones.
- **Stability:** 8 repeated runs gave identical transcripts.

```bash
# New code
env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=$PWD \
  DSQVLA_REPLAY_TRANSCRIPT=$PWD/code_review/evidence/O1/vlm_replay_new.txt \
  .venv/bin/python -m pytest -q -p no:cacheprovider dsqvla/tests/test_vlm_replay.py
# Baseline: the same test file, copied into the bd97680 tree built above
cp dsqvla/tests/test_vlm_replay.py /tmp/e1_o1/base/dsqvla/tests/
(cd /tmp/e1_o1/base && env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=/tmp/e1_o1/base \
  DSQVLA_REPLAY_TRANSCRIPT=$OLDPWD/code_review/evidence/O1/vlm_replay_bd97680.txt \
  $OLDPWD/.venv/bin/python -m pytest -q -p no:cacheprovider dsqvla/tests/test_vlm_replay.py)
diff code_review/evidence/O1/vlm_replay_bd97680.txt code_review/evidence/O1/vlm_replay_new.txt  # no output
```

- **Version detail:** the harness calls `init_planner()` only where it exists (added by S1). At `bd97680` the planner is still built per task.
- **Limit:** the replay checks the task flow for these recorded replies. It cannot show how the real VLM would answer. Fix M1 (a stale verdict applied to a new step) is covered by its own unit test, because the recorded session never forced a step.
