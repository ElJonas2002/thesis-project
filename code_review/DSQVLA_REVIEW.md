# dsqvla code review (W1.1, PLAN-DSQ-02)

- **Reviewer:** E1. **Date:** 2026-12-07. **Baseline:** commit `bd97680` (23 tracked files under `dsqvla/`).
- **Method:** the [clean-code-practices](../.github/skills/clean-code-practices/SKILL.md) skill. For each file I checked design, then correctness, then tests, readability and consistency. Severity: **Must** (bug, data loss, broken contract), **Should** (design, missing tests, misleading docs, significant readability), **Nit** (optional).
- **Baseline checks (at `bd97680`):**
  - `env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=$PWD .venv/bin/python -m pytest -q dsqvla/tests` → **40 passed**.
  - `.venv/bin/python -m flake8 --max-line-length 120 --max-complexity 10 dsqvla` → **16 findings**: 3 too-complex functions (`GroundingBridge.begin_frame` 14, `SQPerceptionSystem.handle` 13, `GroundingBridge.finish_frame` 11) plus 13 whitespace, blank-line or line-length warnings.
- **User-visible** marks changes to CLI flags, config keys, terminal or window commands, or output files.

## Summary

| Severity | Count | IDs |
|---|---|---|
| Must | 1 | M1 |
| Should | 12 | S1–S12 |
| Nit | 19 | N1–N19 |

**Items that change user-visible behaviour** (approved by the coordinator for the owner, plan §7 D10; each is in its own commit named after its ID, so it can be reverted alone):

| ID | Change |
|---|---|
| S1 (F3) | An unknown key under `planner:` stops the program at startup with an error naming the key. Today it is silently ignored. The planner is also built once at startup, not at each `v <task>`. |
| S2 | `--set` with a key that does not exist in the config stops the program at startup (for example `--set planner.check_evry_s=5`). Today it is silently added and ignored. |
| S4 | When a manual prompt (`t`, `b`, mouse drag, right-click) ends a running VLM task, the VLM's box is no longer carried over as a manual box. |
| S6 (F6) | Remove the unused `coordinator:` section from `config.yaml`. Nothing reads it, and `--set coordinator.enabled=...` would still be accepted unless S2 is approved. |
| S7 (F5) | In `selected_object.json` from fixed-box runs, `task_id` changes from `d0` to `manual` (and `target_id` from `d0/target-N` to `manual/target-N`). |
| S5 (F8/D7) | `serve_vlm.sh` serves the pinned revision `ebb281ec…` by default. |

## First-scan findings F1–F10

| # | Verdict | Reason |
|---|---|---|
| F1 | **Confirmed, resolved by D3** | The copies have diverged further than the plan said. Against `HEAD:src/intel_realsense`, `deformable_sq` differs in 23 diff lines (dsqvla inlines `rigid_log_inside_outside` instead of importing `superdec_utils`), `superflex_utils` in 325, `fastsam_utils` in 69 and `bgrem_utils` in 195. The "keep both in sync" note at `perception/superflex_utils.py:5-6` and the "ROS-free copy" note at `perception/sq_records.py:4` are now wrong (S10). No parity test (D3). |
| F2 | **Confirmed, with one more** | `grounding.py:143` `begin_frame` 14 and `inference.py:194` `handle` 13. With `--max-complexity 10`, `grounding.py:201` `finish_frame` (11) also fails (S3). |
| F3 | **Confirmed** | `planner/dsqvla_planner.py:99-102` `**_ignored` hides typos. It also quietly receives `check_every_s`, because `inference.py:226` passes the whole `planner:` section. See S1. |
| F4 | **Confirmed (Nit)** | `inference.py:232` `getattr(self, 'task_actions', [])`: `task_actions` is always set in `__init__`. Same pattern at `inference.py:407` (`count` is always set before `close`). N1. |
| F5 | **Confirmed** | `inference.py:153,175` defaults `task_id='d0'`; `inference.py:14` "D0 grounding"; `config.yaml:74` "Reserved for D2 … D0"; `tests/test_scene_records.py:84` env var `D0_RECORDED_FIXTURE`. S7. |
| F6 | **Confirmed** | `config.yaml:74-75` `coordinator:` has no reader (`grep -rn coordinator dsqvla` finds only the YAML). S6. |
| F7 | **Rejected for `dsqvla/`; mismatch is in the docs** | `config.yaml:56` says `check_every_s: 2`, which matches D6. The code fallbacks (`inference.py:228` `.get('check_every_s', 0)` and `TaskSession(check_every_s=0.0)`) only apply if the key is missing; S1 removes that silent fallback. The mismatch is in `docs/thesis_evidence/THESIS_RESULTS.html:195` ("add `--set planner.check_every_s=5` to ask the VLM every 5 s"). **Coordinator's job.** Also note that the Dec 2 run (`logs/dsqvla/20261202_163252/config.yaml`) ran with `check_every_s: 1.5`, not 2. |
| F8 | **Confirmed** | `serve_vlm.sh:12,15` has no `--revision`. The snapshot `ebb281ec70b05090aa6165b016eac8ec08e71b17` is in `~/.cache/huggingface/hub`. The installed vLLM supports `--revision`, and the tokenizer revision defaults to the model revision (`vllm/config/model.py:624`). S5. |
| F9 | **Confirmed, deferred to W2.2** | `inference_utils/utils.py:50` `[%H:%M:%S]` gives 1 s resolution and no camera frame link. The run log does have one SDK-to-host clock pair per run (`inference.py:368`), but the VLM request and reply lines carry no frame number. Not changed here. |
| F10 | **Resolved at `bd97680`** | `git ls-files dsqvla/tests` lists all 4 test files. Nothing to do in O1. |

---

## Per-file review

### `dsqvla/inference.py` (456 lines)

**OK:**
- Clear stage order in `__init__`. The camera starts last, so a recording does not begin while the networks load.
- `step()` withholds geometry that was not fitted for this frame (`labels=[]` unless `decomposed`).
- Exceptions from SuperFlex are caught per frame, so a bad frame does not end the session.
- The SDK-to-host clock pair is logged once per run.

**Findings:**
- **S1 (F3) Should, user-visible.** `inference.py:226` builds a new `VLMPlanner(**dict(self.cfg.planner))` at each task.
  - Consequences: (a) a typo in `planner:` is silently ignored (see the planner file); (b) a bad value such as `bbox_format: foo` only raises when the user types `v <task>`, and that crashes the running session; (c) each task opens a new `httpx.Client` that is never closed.
  - Fix: build the planner once in `__init__` (`init_planner`), pop `check_every_s` out of the section and pass it to `TaskSession`. Remove `**_ignored`. Close the client in `close()`.
- **S3 (F2) Should.** `handle` (`:194`) has complexity 13. Fix: a dispatch table of small per-command methods, keeping the same order of effects.
- **S4 Should, user-visible.** A manual prompt during a VLM task keeps the VLM box (`:196-201`).
  - `step()` copies the VLM box into `self.bboxes` (`:286`). `handle('bbox')` then calls `end_task()` and `set_prompt(self.texts, self.bboxes + [new])`.
  - Consequence: dragging one box during a task gives **two** boxes (the VLM's and the user's). That takes the multi-box FastSAM route, without grounding. `t <text>` likewise becomes "text + VLM box".
  - Fix: when a manual prompt command ends an active task, start from no boxes. Test: during a task with a located box, `handle([('bbox', b)])` leaves `bboxes == [b]` with single-box grounding.
- **S7 (F5) Should, user-visible in output.** The defaults `task_id='d0'` (`:153`, `:175`) and the "D0 grounding" docstring (`:14`) name a retired work package. Fix: `task_id='manual'`, and reword the docstring.
- **S12 Should.** `make_run_dir` (`inference_utils/utils.py:38`) names the folder by the second and uses `exist_ok=True`. Two runs started in the same second share a folder: `run.log` is appended, and `config.yaml` and `frame_NNNNNN/` are overwritten. Fix: refuse an existing folder and add a `_1`, `_2`… suffix. Test with a fixed clock.
- **N1 (F4) Nit.** `:232` `getattr(self, 'task_actions', [])` and `:407` `getattr(self, "count", 0)` are defensive noise. Use the attributes directly.
- **N2 Nit.** `:251` `_, index, step = event`: `step` is unused.
- **N3 Nit.** `decompose` docstring (`:261`) says "largest-enough instances". It keeps the first `max_instances` labels in id order that have at least `min_points` points, not the largest. Reword to "large-enough".
- **N4 Nit.** `:126` parses the serial back out of `camera.description`. That couples the calibration hash to a display string. Fix: `RealSenseCamera` keeps `device_serial`; the hash input stays the same.
- **N5 Nit.** Line `:15` is 134 characters (E501).
- **N6 Nit.** No range check for `superquadrics.every_n_frames` (0 → `ZeroDivisionError` at `:325`). Low risk; not fixed (no new validation layer).

### `dsqvla/grounding.py` (249 lines)

**OK:**
- The submit/poll `BoxSource` protocol keeps the loop non-blocking.
- Strict matching of response ↔ request (id, prompt version, observation id, age).
- `invalidate()` also revokes snapshots held by callers.
- Box checks run before perception.
- Well tested (`test_grounding_bridge.py`).

**Findings:**
- **S3 (F2) Should.**
  - `begin_frame` (`:143`, complexity 14) does four jobs: check that the observation advances, submit a request, poll and validate the response, and check the box. Fix: split it into `_advance_observation`, `_submit_if_idle`, `_poll_response` and `_accept_box`, with no change in order or effects.
  - `finish_frame` (`:201`, complexity 11): move the status chain into a `_target_status(...)` helper.
- **N7 Nit.** `:150-152`: calling `begin_frame` twice with the *same* observation (not invalidated) raises "reused for a different frame", which is misleading. Not changed (the message is part of behaviour; low value).
- **N8 Nit.** `Validity.INVALIDATED` is also used for "Waiting for a box" (`:168`) and for VLM "no match" errors. A dedicated state would be clearer, but it changes the JSON schema. **Deferred** to W2.2 if the scoring needs it.
- **N9 Nit.** `check_bboxes` is injected from `inference.py` into the bridge (`CheckBoxes`), and box ordering (min/max) is written in three places (`inference.check_bboxes`, `utils.parse_command`, `CvWindow._on_mouse`). It works; not changed (rule of three, low risk).

### `dsqvla/planner/dsqvla_planner.py` (288 lines)

**OK:**
- The VLM runs on one background thread, so the camera loop never waits.
- Prompts treat task text and images as evidence.
- Answer parsing takes the *last* `Answer:` line.
- Box conversion validates and clips.
- Failures are logged and the loop keeps running.

**Findings:**
- **M1 Must. A stale step-check verdict is applied to the next step.**
  - `TaskSession.check` (`:248`) submits `is_done` for the current step. If the user presses `f` (force next) or the step changes before the reply arrives, `poll` (`:263-285`) logs the verdict under the **new** step's name and, on `True`, advances past the new step as well.
  - Consequence: a step can be marked done and skipped using evidence about the previous step. That corrupts the task flow and the O2 metrics M3/M5.
  - Fix: tag the check job with the step index, and ignore (and log) a verdict whose index no longer matches.
  - Test: submit a check, `advance`, resolve the check as `True` → the index does not move.
- **S1 (F3) Should, user-visible.** `VLMPlanner(..., **_ignored)` (`:99-102`) silently drops unknown keys. Remove it (see `inference.py`).
- **N10 Nit.** Lint: `:61,71,105` whitespace-only lines; `:111,123` two blank lines inside the class.
- **N11 Nit.** `TaskSession.close` (`:287`) uses `shutdown(wait=False)`, but Python joins the worker at exit. A VLM request in flight can delay exit by up to `timeout_s` (60 s). Documented here only.

### `dsqvla/inference_utils/utils.py` (163 lines)

**OK:** small, focused helpers. `parse_command` is pure and tested. The stdin reader uses raw reads so `select()` sees queued lines. `save_frame` documents its file layout.

**Findings:**
- **S2 Should, user-visible.** `load_config` (`:25-27`) merges `--set` overrides without struct mode, so a mistyped key is added and ignored. Fix: `OmegaConf.set_struct(base, True)` before the merge; unknown keys then raise `ConfigKeyError` naming the key. Test included.
- **S12 Should.** `make_run_dir` same-second collision; see `inference.py`.
- **F9 (deferred).** `Logger` (`:50`) has 1 s resolution; W2.2.
- **N12 Nit.** `Logger` opens `run.log` without `encoding=` (`:47`). Task text with non-ASCII characters depends on the locale. Fix: `encoding='utf-8'`.

### `dsqvla/inference_utils/visualization.py` (102 lines)

**OK:** small classes. Mouse and keys map to the same command tuples as stdin. The overlay colour matches the 3D colour (`label_rgb`). No findings.

### `dsqvla/inference_utils/config.yaml` (75 lines)

**OK:** every key is commented; units are stated; the planner comment names the server script.

**Findings:**
- **S6 (F6) Should.** `:74-75` `coordinator:` is unused. Remove it.
- **S7 (F5).** The same `:74` comment refers to D0 and D2; it goes with S6.
- F7: `check_every_s: 2` matches D6; no change.

### `dsqvla/perception/superflex_utils.py` (444 lines)

**OK:**
- Preprocessing steps are documented with *why* (training convention, density equalisation).
- Metric functions validate inputs.
- Deterministic RNG; profiling is opt-in.

**Findings:**
- **S10 (F1) Should.** `:5-6` "ROS-free copy … keep both in sync" is now wrong (D3). Remove it.
- **S9 Should.** No test in `dsqvla/tests` covers this module or `deformable_sq`. The ROS tests (`test_superflex_runner.py`, `test_deformable_sq.py`, `test_sq_metrics.py`) are being deleted with the ROS package, so the master copy would lose all its geometry tests. Fix: add focused tests against `dsqvla` (canonical-frame round trip in `postprocess`, `bend`/`unbend` inverse, rigid reduction, zero Chamfer distance on a perfect surface).
- **S11 Should (outside my scope, for the coordinator).** `scripts/superdec_offline.py:33-34` and `scripts/eval_segmentation.py:42` still import `intel_realsense.*`. They will break once the owner deletes the ROS package. The quality-metric functions here (`evaluate_quality`, `occupancy_iou`, `surface_quality_metrics`) have no caller inside `dsqvla` and are only kept for those scripts. Fix: point the scripts at `dsqvla.perception.*`.
- **N13 Nit.** Lint: `:56,85` trailing whitespace; `:65` 122 characters. Typo "scene.s" at `:99`.
- **N14 Nit.** `torch.load(..., weights_only=False)` (`:304`) unpickles the checkpoint. That is acceptable for the local, trusted `superflex/checkpoints`, but never point it at a downloaded file. Documented only.

### `dsqvla/perception/deformable_sq.py` (276 lines)

**OK:**
- Excellent module docstring (deformation order, units, reference to the training loss).
- Numerically careful `bend`/`unbend` (written in `k·w`, so `k = 0` is exact).
- Named epsilons explain *why*.

**Findings:**
- **S9** (shared with `superflex_utils`): no tests in `dsqvla`.
- **N15 Nit.** `has_deformation` and `surface_samples` have no caller in `dsqvla` or `scripts`. They are small, and kept for the metrics scripts; not removed.

### `dsqvla/perception/bgrem_utils.py` (215 lines)

**OK:**
- Vectorised RANSAC with least-squares refinement.
- Comments explain the depth-error-grows-with-z² budget and the both-extrema rule.
- `TableParams.from_dict` keeps the config typed.

**Findings:**
- **N16 Nit.** The `reject_flying_pixels` docstring (`:22-38`) lists `in_volume` as a parameter (it is not one), and the order does not match the signature. The default `edge_reference=1.2` differs from the config and `TableParams` value 0.1 (callers always pass it). Fix the docstring; no default change.
- **N13 Nit.** Lint: `:72` 124 characters; `:77` trailing whitespace.

### `dsqvla/perception/fastsam_utils.py` (158 lines)

**OK:** the "segment everything, filter by table, then prompt" order is documented. The palette is deterministic.

**Findings:**
- **N17 Nit.** `write_capture` (`:124-158`) returns `(written, failed)`, but `written` lists every name, including the failed ones. Callers only use `failed`. Fix: say "image names" in the docstring.
- **N12 Nit.** `info.txt` is opened without `encoding=` (`:150`); a prompt with non-ASCII text depends on the locale.

### `dsqvla/perception/camera.py` (124 lines)

**OK:** a clean wrapper. Filter order is fixed as librealsense recommends. Buffers are copied before the SDK recycles them. The end of a bag is signalled as `None`.

**Findings:**
- **N18 Nit.** `read()` (`:100-101`) recurses on an incomplete frameset. A long run of incomplete sets could hit the recursion limit. Fix: a `while True` loop (same frames returned).
- **N4** (see `inference.py`): expose `device_serial`.
- **N13 Nit.** Lint: `:37,75` whitespace-only lines.

### `dsqvla/perception/scene_records.py` (172 lines)

**OK:**
- Strong invariants in `__post_init__`.
- `qualified()` re-checks freshness against the caller's clock.
- The JSON round trip is lossless and tested.
- Deterministic `scene_summary`.

**Findings:**
- **N15 Nit.** `scene_summary` and `is_actionable` are only used by tests (they are reserved for a future planner context). Kept: small, tested, part of the record contract.

### `dsqvla/perception/sq_records.py` (74 lines)

**OK:** one flat record dtype with documented units. Shepperd's quaternion method is explained.

**Findings:**
- **S10 (F1) Should.** `:4` "ROS-free copy of the helpers in `src/intel_realsense/...`": remove it (D3).

### `dsqvla/inference.sh` (6 lines)

**OK:** resolves the repository root from its own location, then runs `exec`. No findings.

### `dsqvla/serve_vlm.sh` (12 lines)

**OK:** binds `127.0.0.1` only. One sequence and two images per prompt keep memory bounded. `VLLM` and `GPU_UTIL` can be overridden from the environment.

**Findings:**
- **S5 (F8/D7) Should, user-visible.** No `--revision`. Fix: pin `ebb281ec70b05090aa6165b016eac8ec08e71b17` for the default model, overridable with `REVISION=`. For a different model the pin is not applied unless `REVISION` is given.

### `dsqvla/tests/test_inference_freshness.py` (264 lines)

**OK:** covers every withheld-geometry path, cadence, save-time age re-check and the prompt routes, with fakes instead of the GPU.

**Findings:**
- **N19 Nit.** The fixture builds `SQPerceptionSystem` with `object.__new__` and sets internals by hand, so it is coupled to attribute names. Acceptable for a CPU integration test; kept.

### `dsqvla/tests/test_grounding_bridge.py` (107 lines)

**OK:** box validation, late and foreign responses, and invalidation while a request is pending. No findings.

### `dsqvla/tests/test_vlm_planner.py` (106 lines)

**OK:** a real `httpx.MockTransport`, so no network is used; covers box conversion, answers and the step walk.

**Findings:** M1 and S4 need new tests (W1.2). There is no test of the recorded-reply task flow (added in W1.3 as `test_vlm_replay.py`).

### `dsqvla/tests/test_scene_records.py` (96 lines)

**OK:** schema round trip, freshness and a deterministic summary.

**Findings:**
- **S8 Should.** `test_recorded_primitives_and_plane_load_without_conversion` (`:81-96`) reads `logs/dsqvla/20261125_110239/frame_000006`, which is untracked, so the test **fails** on a fresh clone. Fix: `pytest.skip` when the fixture is missing.
- **S7 (F5).** The env var name `D0_RECORDED_FIXTURE` (`:84`) becomes `DSQVLA_RECORDED_FIXTURE`.

### `dsqvla/__init__.py`, `dsqvla/perception/__init__.py`, `dsqvla/planner/__init__.py`, `dsqvla/inference_utils/__init__.py` (empty)

**OK:** empty package markers. No findings.

---

## W1.2 status

- **Commits:** 16, from `bd97680..631db67`, one concern each.
- **Final checks:** 59 tests pass (40 baseline + 19 new); flake8 at 120 columns and complexity 10 is clean.
- **Regression evidence:** [evidence/O1/README.md](evidence/O1/README.md).

| ID | Status |
|---|---|
| M1 | **Fixed** in `ffa2a7b` (test fails on `bd97680`) |
| S1 (F3) | **Fixed** in `30b4b75` (2 tests) |
| S2 | **Fixed** in `2cdbd64`. Every key the code reads already exists in `config.yaml`, so no key was added. The test checks that a typo fails and that a known key works. |
| S3 (F2) | **Fixed**: `5df0f6f` (`begin_frame`, `finish_frame`) and `93348f1` (`handle`, plus a routing test that passes on `bd97680` too). The golden replay is unchanged. |
| S4 | **Fixed** in `be405c2` (2 tests) |
| S5 (F8/D7) | **Fixed** in `20a2e3c`. Checked with a stand-in `vllm` that prints its arguments; no server was started. |
| S6 (F6) | **Fixed** in `bd79f1c` |
| S7 (F5) | **Fixed**: docstring in `519f766`; defaults and env var in `631db67` (test) |
| S8 | **Fixed** in `dd5b954` (fails on `bd97680` when the fixture is absent) |
| S9 | **Fixed** in `d75b9e3` (9 geometry tests; a mutation check confirmed the runner test catches a missing frame undo) |
| S10 (F1) | **Fixed** in `519f766` |
| S11 | **Deferred**: `scripts/` is outside E1's write scope. For the coordinator: point `scripts/superdec_offline.py` and `scripts/eval_segmentation.py` at `dsqvla.perception.*` before the ROS package is deleted. |
| S12 | **Fixed** in `1eebe5d` (test fails on `bd97680`) |
| N1, N2, N4, N18 | **Fixed** in `45d0ad8`. N4 is confirmed by the same calibration hash in the golden runs. |
| N3, N5, N16, N17 | **Fixed** in `519f766` |
| N10, N13 | **Fixed** in `ab136d6` (and the "scene.s" typo in `519f766`) |
| N6 | **Deferred**: no config range-validation layer (YAGNI); `every_n_frames: 0` is not a realistic setting |
| N7, N8 | **Deferred** to W2.2: they change a log message or the `selected_object.json` validity values, so they are better decided together with the event-log schema |
| N9, N15, N19 | **Kept as they are**: they work, have low risk and are tested; changing them would be churn |
| N11, N14 | **Documented only**: no code change needed |
| N12 | **Deferred**: no observable effect under this machine's UTF-8 locale, and a test would need a non-UTF-8 locale |
| F7 | **No `dsqvla` change** (code and config say 2 s, per D6). For the coordinator: `docs/thesis_evidence/THESIS_RESULTS.html:195` |
| F9 | **Deferred** to W2.2 (robot-test instrumentation) |
| F10 | Already resolved at `bd97680` |
