# R1 independent review of Objective 1 (W1.4, PLAN-DSQ-02)

- **Reviewed:** `bd97680..HEAD` (17 commits, `ffa2a7b` … `f02ea53`) on `dsqvla/`.
- **Verdict: ACCEPT-WITH-LIMITS.** No Must findings. The limits below belong in the thesis.

## What I re-ran

| Check | Command (from repo root) | Result |
|---|---|---|
| Tests on HEAD | `env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=$PWD .venv/bin/python -m pytest -q -rs dsqvla/tests` | 59 passed, 0 skipped |
| Lint | `.venv/bin/python -m flake8 --max-line-length 120 --max-complexity 10 dsqvla` | clean |
| New tests on old code | `git archive bd97680 dsqvla` into `/tmp/r1/base`, HEAD versions of the 5 test files copied in, full suite run | 8 failed, 51 passed. The 8 failures are exactly the new behaviour tests: M1 (1), S1 (2), S2 (1), S4 (2), S7 (1), S12 (1) |
| Replay sensitivity | HEAD copy in `/tmp/r1/mut`, one mutation at a time, replay test only | skipping a step (index 0) fails; inverted check verdict fails; removing the M1 guard still passes (expected, see limit 3) |
| Golden replay | one baseline run and one HEAD run, same driver and arguments as the O1 README (about 2 min each, GPU free) | 33/33 frames; object count, primitive count and selected-object fields equal; largest parameter difference 5.2e-4, inside E1's measured noise 6.3e-4 and allowance 1.26e-3 |
| Boundaries | `git diff --name-only bd97680..HEAD \| grep -v -e '^dsqvla/' -e '^code_review/'`; `git diff --cached --name-status` | no other paths changed; 24 staged `D`, all under `src/intel_realsense/` |

The two statements about the VLM replay are both true: it passes on `bd97680` and on HEAD (so the refactors kept the task flow), and it fails when I change the task flow.

## Diff review

- **Commits:** each is one concern. The refactors (`5df0f6f`, `93348f1`, `45d0ad8`) are behaviour-preserving. I checked in detail:
  - `grounding.py`: the `begin_frame` split keeps the return paths and the late-response condition (`_is_current` is the exact negation of the old test). `_fit_outcome` keeps the order of the status checks.
  - `inference.py`: the handler table matches the old if/elif chain; `camera.read()` loop replaces the recursion with the same behaviour; `device_serial` feeds the same calibration hash (all three golden logs show `10da4d2f…`).
- **M1 (`ffa2a7b`):** correct. The job now carries the step index it was started for. A stale verdict is logged and dropped. A same-step `retry` is not affected.
- **S1:** correct. The planner is built once, unknown keys raise `TypeError`, and the client is closed in `close()`.
- **S2:** `set_struct` rejects unknown `--set` keys. The tests cover a typo and a known key.
- **S4:** correct. `end_task()` plus `bboxes = []` only runs when a task is active.
- **S7, S12:** correct. `make_run_dir` is race-safe because it relies on `mkdir()` raising `FileExistsError`.
- **S5:** `serve_vlm.sh` was read only. The pin applies to the default model, and `REVISION` overrides it. I did not start vLLM.
- **No speculative code or new features found.**

## Findings

### Must
None.

### Should
1. **`dsqvla/inference.py`, `init_planner`:** `settings.pop('check_every_s')` raises a bare `KeyError` if the key is missing. The old code used `.get('check_every_s', 0)`. The shipped config has the key, so this only matters for hand-edited configs. Fix: `settings.pop('check_every_s', 0)`, or leave as is and accept the stricter behaviour.
2. **E1's `DSQVLA_REVIEW.md` completeness:** the review did not mention that `close()` now needs `self.count`, which exists only after `run()` starts (the old code used `getattr(self, 'count', 0)`). Today `close()` is only reached from `run()`'s `finally` and from one test that sets `count`, so nothing breaks. Fix: set `self.count = 0` in `__init__`.
3. **`dsqvla/inference.py`, `__init__`:** if a later `init_*` step fails (camera, SuperFlex), the VLM `httpx.Client` made by `init_planner` is never closed. Harmless at process exit. Fix: none needed unless the system is built more than once per process.

### Nit
- `handle()` builds the 11-entry lambda table on every call. It runs once per frame at most, so this is cosmetic; a module-level dispatch by method name would be cleaner.
- `_fit_outcome` takes 7 parameters. It is acceptable for a pure function; a small dataclass would help if it grows.
- E1's counts changed between messages (53/54/59). The README states the final 59 correctly.

## Golden replay method: sound, with limits
- Two baseline runs measure run-to-run noise, and the factor 2 was fixed before the new run. This is a reasonable regression check for "same perception output".
- I reproduced it independently with one baseline and one HEAD run, and got the same conclusion.
- The scene is static with one selected object, and 33 of 818 frames are used. It proves that the code change did not move the output; it does not prove the output is correct.

## Limits to state in the thesis
1. **Refactor equivalence was tested, not proven.** It is shown on one recorded static scene (33 frames, one fixed box) plus unit tests.
2. **Noise is estimated from two runs.** The 2× allowance is a judgement, not a statistical bound. Parameter differences are about 5e-4 at most.
3. **The VLM path was tested with recorded replies from one session (4 tasks), through a stub server.** It shows the task flow is unchanged. It says nothing about the real VLM's answers. The M1 fix is covered only by its own unit test, because the recorded session never forced a step.
4. **Intentional behaviour changes:** M1, S1, S2, S4, S6, S7, S12 and the `serve_vlm.sh` revision pin. Fixed-box runs now write `task_id: manual`, not `d0`, so old and new `selected_object.json` files differ in that field only.
5. **Not done:** S11 (`scripts/` still point to the ROS copy), no live camera run, no live VLM run.

## Clean-up
`/tmp/r1` is removed at the end of this review. I made no commits and no edits to `dsqvla/`.
