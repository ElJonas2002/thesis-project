# R-PP-ADD2: independent re-review of the fail-closed status addendum (read-only, CPU-only)

Reviewer: R-PP-ADD2. No code, run tree or Orchestrator file was edited. All fault injection ran on copies under `/tmp/radd2/`. `CUDA_VISIBLE_DEVICES=` was set for every run.

## Verdicts
- **(i) Accept pilot + b1 via `.status_v2`: GO.**
- **(ii) Release the remaining 14 bags: GO, only if the Orchestrator's written release contains the preconditions in item 6.** The GPU margin is thin and the VRAM monitor is a hard requirement.

## Pins (re-hashed by me)
| Item | Result |
|---|---|
| decision file `c386b459…c305` | match |
| tool `f9280779…3137` | match |
| test `ce12809c…e7db` | match |
| producer `0adcaef1…2a17` | match, unchanged |
| source indexes `dcd32b6d…`, `6d8dac01…` | match |
| `.status_v1` indexes `d7b2b667…`, `8ada165b…` | match, not overwritten |
| `.status_v2` indexes `83c7b7e3…`, `06240f34…` | match |
| HANDOFF | **MISMATCH.** It is now `29d186f6f60efee2f27ec0dce08a1751542046c6390c176e94b849043e656fd1` (17,765 B, mtime 21:15:05). That is neither the pinned `464802a3…` nor the executor's `b7378968…`. See item 5. |

Decision file check:
- The first 13,326 bytes hash to `c4c72df9…49ce`, the `review_sha256` pinned in the v2 trees. The current file is therefore that pre-F version plus one newline and an appended Addendum F.
- Addendum F adds no tool requirement. It only corrects the sub-code order, says there is no arrays-only fallback, requires two HANDOFF wording fixes, and says to pin the final shas.


## 1. Addendum E order 1: PASS
Code read: `check_frame`, `derive_frame`, `build`, `verify`.
- `check_frame` reads only `perception.npz` and `superquadrics.npz`. It checks:
  - manifest frame mask count against the saved mask count;
  - point counts;
  - `eligible_instances`;
  - per-variant per-label rows against the NPZ rows;
  - the per-variant manifest total against the NPZ total;
  - rows only on labels with observed points;
  - zero-point labels having 0 rows and an explicit `NO_OBSERVED_POINTS` in both variants;
  - unpaired frames having no masks, points, rows or instances and an all-false `depth_valid`.
- `derive_frame` runs it on the source frame and again on the corrected frame.
- `build` calls `verify()` on the partial tree and only then calls `os.rename`.
- `verify()` rebuilds each frame from the source manifest and NPZs, and compares the published frame to the rebuilt one. It does not trust the published manifest.

My fault injection (real pilot copy, with `os.rename` instrumented). In every case no `.status_v2` or `.partial` was left and the rename count was 0:
- mask count +1 → `manifest mask count 27 != saved 26`
- mask count −1 → `25 != 26`
- rigid rows +5 → `rigid rows 7 != npz 2`
- deformable rows = 999 → `deformable rows 999 != npz 3`
- unpaired frame with points = 3 → rejected
- clean_labels sabotaged on all frames → replay mismatch, frame_0
- clean_labels sabotaged on the last paired frame only → replay mismatch at frame_448

Forged re-signed v2 output (index and manifest sha rewritten consistently). `verify()` caught all four:
- mask count forged to 1
- rows forged to 77
- reason code altered → "differs from the re-derived one"
- instance added to an unpaired frame → "unpaired frame is not empty"

A clean build verified with `[]`.

## 2. Order 2: PASS
`derive_frame` calls `frame_support` on every frame with `depth != None`. `frame_support` compares re-derived `points` and `point_ids` to the saved arrays exactly. A mismatch raises before the partial tree is written and before the rename. The last-paired-frame sabotage above confirms the replay is not limited to frames that need a reason.

One scope note: a paired frame with zero masks gets only the empty and depth-validity checks. That is harmless, because there is nothing to replay.

## 3. Order 3: PASS
- The §7 suite gave **370 passed, 0 skipped** (grep for SKIP found nothing).
- The three required rejections exist:
  - wrong frame mask count;
  - inflated deformable row count;
  - replay mismatch, with `clean_labels` monkeypatched so the bag hash still passes.
- Extras: geometry on an unpaired frame, and a forged re-signed output.
- Each test fails if the matching check is removed, because it asserts the error message and that no output tree exists.
- The old bag-hash-only test is gone.
- Small gap: the replay test breaks all frames at once. I covered the single-frame case by hand (above); it is not in the suite. This is not a blocker.

## 4. Order 4: PASS
My own NPZ recount script (`/tmp/radd2/indep.py`) parsed `mask_shape`, `point_ids` and `records_*` directly. It did not use the tool.

| Tree | Labels | Existing | New | Codes | Unpaired | Paired | Faults |
|---|---|---|---|---|---|---|---|
| pilot | 1,948 | 1,734 | 214 | 2 + 212 | 6 | 71 | 0 |
| b1 | 21,145 | 20,177 | 968 | 1 + 967 | 5 | 701 | 0 |

- Every label has mask count, per-variant rows and totals consistent.
- All zero-point labels have 0 rows and are explicit in both variants.
- Unpaired frames are empty.
- The tool's own `verify()` on both real v2 trees returned `[]` (94 s wall).
- The v2 index metadata carries `review_sha256 = c4c72df9…49ce`, `tool = f9280779…`, `test = ce12809c…`. All three are correct.
- `.status_v1` indexes are unchanged.

## 5. Order 5: PASS on content, with one pin mismatch
HANDOFF section "E-PP-FIX" plus "Corrections per Addendum F" contains:
- the new tool, test and tree shas;
- the counts 1,948 = 1,734 + 214 (2 + 212) and 21,145 = 20,177 + 968 (1 + 967);
- the 14-gap schedule: 6 pilot + 5 b1 (153718:342; 154226:786; 154831:192/510/582) + 3 remaining (155537:785; 155908:24; 160301:552);
- the fingerprint note;
- the replay-scope correction (the old tool replayed only frames that needed a reason; the final tool replays all paired frames);
- the b1 VRAM coverage of 354.8 of 540.75 s (843 samples), still partial.

I recomputed the fingerprint with `source_fingerprint()`:
- Excluding only the two addendum files: `5a004341…de18`, equal to the reviewed value.
- Unfiltered: `1021c962…afe0`. This is the exact two-file delta and replaces the `4f0c2476…` projection.

The HANDOFF sha differs from both reported values (`464802a3…`, `b7378968…`). I had no copy of `b7378968…` to prefix-compare, so "notes-only append" is verified by reading content only. The shown sections are notes with no code or result changes. **Must-fix: the Orchestrator should re-pin HANDOFF at `29d186f6…` or ask the executor to freeze it.**

## 6. Release readiness for the 14 bags
Bags: 20261130_ 155537, 155732, 155908, 160301, 160618, 160951, 161053, 161218, 161302, 161447, 161534, 161644, 161753, 162123.

The written release must contain:
1. **Pins.** Decision `c386b459…`, producer `0adcaef1…`, tool `f9280779…`, test `ce12809c…`, and HANDOFF at its re-pinned sha. The executor must re-hash all of them before launch and stop on any difference.
2. **Fingerprint.** Record the expected unfiltered fingerprint `1021c962…afe0`, and that excluding the two addendum files gives `5a004341…de18`. Present this as a known two-file delta, not as drift (§6.3).
3. **GPU budget.** About 26 GPU-min remain against a ~23.9 min p95 projection, leaving about 2 min of margin and no room to re-run a bag.
   - Set a hard stop: abort at ≤ 1 min remaining.
   - Do not re-run any bag without new written approval.
   - Consider releasing in batches, such as b2 and b3, so a stop leaves a publishable partial and the ledger is checked between batches.
4. **VRAM monitor.** It is required for the whole run and must be a separate, flushed, timestamped log.
   - The b1 monitor died with the driver after 354.8 s.
   - The release must require coverage ≥ 95% of wall time, and the executor must report the coverage.
   - It must also name a stop rule if the monitor or driver dies.
5. **Frame-gap expectations.** Expect 3 unpaired gaps (155537:785; 155908:24; 160301:552) and reproduce them as empty-geometry frames.
6. **Status trees.** After each published run, build `<run>.status_v2` with the same tool, using `--review-sha256 c386b459…` and the test sha, and run `verify()` before reporting DONE. Never overwrite an existing tree.
7. **Acceptance.** Run-level counts must satisfy labels = existing + new, with the sub-code split. A fresh independent review is required before acceptance.
8. **Source integrity.** `pilot_161844_v1`, `bulk_b1` and both `.status_v1` and `.status_v2` trees stay byte-unchanged. Bags stay read-only.
9. **Known carry-overs.**
   - GPU model outputs are not bit-reproducible.
   - NPZ byte hashes vary.
   - The operator and robot arm are masked as instances.
   - Warm-up frames carry EXPOSURE_WARMUP flags.
   - b1 VRAM coverage was partial (still a limitation on the b1 results).

## Must-fix summary
1. Re-pin HANDOFF at `29d186f6…`; the pinned `464802a3…` and the reported `b7378968…` are both stale.
2. Add the release preconditions in item 6 above, especially the VRAM monitor coverage and the hard GPU stop.
3. Optional: add a single-frame replay-mismatch test.
