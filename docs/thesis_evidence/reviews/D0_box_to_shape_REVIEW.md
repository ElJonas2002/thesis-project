# R-D0 independent review: O3 phase D0 (grounding bridge)

Reviewer: R-D0 (read-only, CPU only; no GPU replay, no network). Handoff copy: `HANDOFF.md` (sha256 fcb643e6…).

## Verdict: ACCEPT-WITH-LIMITS

| # | Item | Result |
|---|---|---|
| 1 | Hash and lease integrity | PASS |
| 2 | Protected SuperFlex files unchanged | PASS |
| 3 | Tests | PASS (see note on the command) |
| 4 | Replay evidence | PASS |
| 5 | Contract semantics | PASS (with limits) |
| 6 | Scope | PASS |

## 1. Hash and lease integrity: PASS
- Live hashes match the handoff: inference.py 551aec2e, utils.py 301f6a19, config.yaml de2efc49, grounding.py 52048280, scene_records.py 4761f625, tests 689cbd9b / 8b95e5b5 / 644164bf. V1's config patch has not yet been applied (the file is still de2efc49).
- LOCKS.md holds three LOCK/UNLOCK pairs by O3-D0 (utils.py, inference.py, config.yaml). The before/after SHAs match the handoff and the live files, and no lease is open.
- I diffed inference.py and utils.py against the B0 archive (`dsqvla_src.tar.gz`), and config.yaml against the verified pre-edit copy (sha dc56c169). The set of changed lines equals the staged patch in `~/.thesis-staging/D0/patches/*.patch` for all three files.
- config.yaml: D0 added only the `grounding:` section (`max_observation_age_s`, `min_box_px`, `ambiguity_iou_margin`) and a reserved `coordinator: {enabled: false}`.

## 2. Protected files: PASS
`dsqvla/perception/superflex_utils.py` is e6f0a716… and equals the B0 archive copy. `src/intel_realsense/intel_realsense/superflex_utils.py` is 52f88735…, equal to the `inputs.jsonl` entry. The `make_runner(...)` call in inference.py is unchanged.

## 3. Tests: PASS
- D0: `CUDA_VISIBLE_DEVICES= PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -B -m pytest dsqvla/tests -q -p no:cacheprovider` gave **32 passed**.
- SuperFlex suite (test_superflex_runner, test_deformable_sq, test_sq_metrics) gave **80 passed, 1 skipped** (PVCNN needs CUDA).
- Note: the handoff does not give the SuperFlex command. Without the ROS Jazzy paths it fails collection or gives 77 passed / 4 skipped (the 3 evaluator tests skip because the ROS message helpers are missing). I got 80/1 with `PYTHONPATH=src/intel_realsense:/opt/ros/jazzy/lib/python3*/site-packages:/opt/ros/jazzy/local/lib/python3*/dist-packages` and `LD_LIBRARY_PATH=/opt/ros/jazzy/lib`. Please record this command in the handoff.

## 4. Replay evidence (`logs/dsqvla/20261127_165652`, git-ignored): PASS
Re-derived from the run folder alone:
- 33 frames: 26 VALID, 7 EMPTY_MASK.
- Observation ids are strictly monotonic (0..32).
- `superquadrics.npz` frame_number and timestamp_ms match the record's observation in all 33 frames.
- VALID (26/26): `sq_observation_id == observation_id`, the primitives carry exactly one instance, and it equals `instance_label`.
- Withheld records (7/7): no primitives and no foreign `sq_observation_id`.
- 0 invariant violations.
- The clock-pair line is present in `run.log` (line 7): SDK 1795626319341.5894 ms → 23351.155614194 monotonic s / 1795820213.2771523 Unix s, with the calibration sha.

## 5. Contract semantics: PASS (with limits)
- The box source is `FixedBoxSource` (a fixed `--bbox`) behind a `BoxSource` submit/poll protocol, so a mock can be swapped in. There is no planner, VLM or network import in grounding.py or scene_records.py.
- Freshness:
  - `SelectedObjectRecord.qualified()` returns STALE when `sq_observation_id` differs from the observation id, or when the age is outside [0, max_age_s]. It returns INVALIDATED on a prompt-version change.
  - Late or mismatched box responses give LATE_RESPONSE, and `invalidate('motion')` withholds the record and requires a new observation.
  - Unit tests cover all of these.
- Original behaviour is preserved. Text prompts and multi-box prompts still take the original route through `segment_on_table(..., bboxes=self.bboxes)`. With no prompt the step returns idle as before, and `make_runner` is untouched. Only a single `--bbox` with no text is routed through the bridge. That is the intended D0 change, and no config switch is needed.
- `coordinator.enabled: false` is only a config key; nothing in `dsqvla/*.py` reads it.

## 6. Scope: PASS
- The repository shows only `dsqvla/` untracked, and nothing is committed (HEAD is still 4a3247e).
- D0 touched only its own O3 files and the three leased shared files. There is no D1/D2 code.
- The handoff relocation and the missing `Handoffs/` directory were not treated as drift, per the Orchestrator ruling.

## Limits and conditions (ACCEPT-WITH-LIMITS)
1. STALE, and the age window in general, is verified by unit tests only. In the replay, frames arrive faster than the 1.0 s window, so it was never exercised live. 7 of 33 frames are EMPTY_MASK, so this is not a full-sequence success claim.
2. Timestamps are host-receive time, not sensor time (the O3-6 convention). The 1.0 s age limit and the 0.05 IoU ambiguity margin are provisional.
3. Instance labels are frame-local (the same target was labelled 1, 2 and 10). Downstream D1/D2 must not track by label.
4. Record the SuperFlex test command with the ROS paths (see item 3) in the handoff or evidence.
5. The test files are not to be committed, per the O3-7 rule.
6. When V1's config.yaml patch lands, the hash should be cfb53094. That chain is authorized.
7. D1/D2 stay gated on G1.
