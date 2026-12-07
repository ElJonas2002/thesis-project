# REVIEW_BULK2 — independent review of bulk2_b2, bulk2_b3, bulk2_b4 (R-PP-BULK2)

Read-only, CPU-only (`CUDA_VISIBLE_DEVICES=` throughout). Nothing was edited except this file. Scratch scripts were in `/tmp` (`rbulk2_check*.py`).

## Verdict: **GO**
Accept `bulk2_b2`, `bulk2_b3` and `bulk2_b4` as data through their `.status_v2` trees. With `pilot_161844_v1` and `bulk_b1` this completes the 20-bag dataset. Must-fix items: **none**. Accepted as data, not as thesis results.

## Pins (re-hashed by me; all match)
- producer `0adcaef1…2a17`, tool `f9280779…a3137`, test `ce12809c…e7db`, RELEASE_BULK2 `16c46f39…8acde`, REVIEW_ADDENDUM2 `bf1faddd…da22`, DECISION_ZERO_SUPPORT `c386b459…c305`: OK.
- `HANDOFF.md` on disk is `fc8e8d86…4314`, equal to `snapshots/HANDOFF.fc8e8d86.md`. `HANDOFF.29d186f6.md` (17,765 B, the pin at launch) is a byte-exact prefix of it. The only difference is the appended section "Bulk2 (…) appended 21:50" (13 added lines, no in-place edits). PASS.
- Source `index.json`: b2 `d123d8eb…`, b3 `a84b9fbd…`, b4 `d37993e3…`; `.status_v2` index: b2 `52f0557e…`, b3 `c2ded68e…`, b4 `df14d51e…`. All match.
- Accepted trees: index shas `pilot dcd32b6d`, `b1 6d8dac01`, `status_v1 d7b2b667 / 8ada165b`, `status_v2 83c7b7e3 / 06240f34` all match. Zero files in these six trees are newer than REVIEW_ADDENDUM2. `verify_run` on pilot and b1 and `verify()` on their `status_v2` are `[]`. Unchanged.

## 1. Release compliance — PASS
- Per-manifest run context, identical for every bag of a run: source fingerprint `1021c962…afe0` (unfiltered), `plane_start_s=1.0`, `gpu_release="RELEASE_BULK2 bf1faddd"`, run-ids `bulk2_b2/b3/b4` (fresh).
- Bag sets equal the release exactly, and the full set of 20 equals `preflight.json` recording_ids.
- The driver (`/tmp/pp_bulk2.py`, sha `475b1911…`) re-hashes all pins plus the pilot/b1 indexes, computes the fingerprint (1021c962 and the filtered 5a004341), and refuses a run-id that already exists. It enforces remaining ≥ forecast+1.5, checks the GPU is idle, and runs `timeout (remaining−1)·60 s` plus `--budget-minutes remaining−1` with no retry loop.
- Budgets in the manifests: b2 25.0, b3 17.88, b4 13.11. These equal 26.0−0−1, 26.0−7.121−1 and 26.0−11.890−1. PASS.
- Budget recomputed: ledger walls 427.24 + 286.17 + 292.15 = 1005.56 s = **16.76 GPU-min**. The run-log birth→last-write times (426 s / 285 s / 291 s) agree within ~1 s. The runs were sequential with no overlap. Producer-internal walls are 425.6/284.8/290.6 s. Remaining 9.24 of 26.0; total 26.66 of the 35 ceiling. PASS.
- The fingerprint, pin and no-retry claims rest on the driver code and the manifests. The driver's stdout was not archived (see L8).

## 2. VRAM monitor — PASS
Recomputed from the CSVs against the process window (log birth → last write; window uncertainty ≈ ±1 s):

| run | rows | CSV span vs wall | coverage | max gap | peak MiB | min free | idle before/after |
|---|---|---|---|---|---|---|---|
| b2 | 1,342 | 432.1 s vs 427.2 s | ≈100% (executor 99.92%) | 0.417 s | 1,608 | 86.9% | 94/94 MiB |
| b3 | 904 | 291.0 s vs 286.2 s | ≈100% (99.89%) | 0.364 s | 1,834 | 85.1% | 94/94 |
| b4 | 920 | 297.0 s vs 292.1 s | ≈100% (99.88%) | 0.364 s | 1,620 | 86.8% | 94/94 |

- The monitor started before the producer and ended after it.
- There are no ERROR rows and no gap over 1 s.
- Free VRAM stayed far above 15% (min 85.07%).
- I could not re-derive the executor's exact 99.9% to the digit, because the driver's start/end timestamps were not saved. Mine is ≥99.9% by construction of the window, far above 95%. PASS.

## 3. Integrity of the new runs — PASS
- `verify_run` is `[]` on b2, b3 and b4. Each index is `complete=true` with `expected_ids` equal to the release set. Every manifest has `status=completed`, and the on-disk bag sha equals the manifest's bag sha.
- Schedule: I re-implemented the sampler (5 Hz grid ±50 ms, FIRST, LAST, first ≥1 s) and the 20 ms depth pairing directly from the SQLite bags. (Re-implemented from the contract's rules; the colour and depth message IDs used are those in the manifest.) Frame numbers, colour IDs and depth IDs match for every frame of every bag. Totals: **584 / 424 / 415 = 1,423**. No extra or missing frame directories.
- Unpaired frames are exactly 155537:785, 155908:24, 160301:552 and none elsewhere. Each has `depth is None`, 0 masks, 0 points, all-false depth_valid, 0 SQ rows (deformable and rigid) and no instances.
- RGB: `rgb.png` is pixel-identical to the decoded bag colour frame for **all** 1,423 frames (0 mismatches), a stronger check than the ≥5 per bag required.
- Plane: in every frame the NPZ plane equals the manifest plane. The normal is unit-length. Three candidates were accepted per bag from frames 31/36/42 (≥1.03 s, so after `--plane-start-s 1.0`). Observed points sit above the plane (1st percentile height 0.0107–0.0120 m, all ≥ the 0.01 m clearance; median 0.08–0.17 m). The plane is nearly identical across all 14 bags (normal ≈ (−0.008, −0.843, −0.538), offset 0.528–0.536 m), consistent with a fixed camera mount.
- Deformation fields: rigid rows 87,092 / 51,045 / 52,050, with **0** nonzero taper/bend values. Deformable rows 55,465 / 32,522 / 33,160 with nonzero taper/bend values (443,720 / 260,176 / 265,280 nonzero entries). PASS.

## 4. Status trees — PASS
My recount is from the NPZs: per label, points from `point_ids`, rows from `superquadrics.npz`. Labels with 0 points are NO_OBSERVED_POINTS, 1–511 are TOO_FEW_POINTS, and ≥512 with rows in both variants are OK. This was compared label by label with the source manifest instance rows and statuses (0 mismatches).

| run | labels | existing | new | MIN_BLOB / OWNERSHIP_OR_PLANE |
|---|---|---|---|---|
| b2 | 16,154 | 14,913 | 1,241 | 1,237 / 4 |
| b3 | 9,961 | 9,398 | 563 | 561 / 2 |
| b4 | 10,537 | 9,701 | 836 | 829 / 7 |
| total | 36,652 | 34,012 | 2,640 | 2,627 / 13 |

- Per variant (identical for deformable and rigid): OK 32,821 (14,420 + 9,101 + 9,300), TOO_FEW_POINTS 1,191 (493 + 297 + 401), NO_OBSERVED_POINTS 2,640, FIT_FAILED 0, no eligible label without rows. Matches.
- The sub-code split in the trees equals the table above.
- `pp_status_addendum.verify(status_v2, run)` returns `[]` for b2, b3 and b4. This re-derives every claim from the bag, plane and NPZs.
- Metadata in the tree index and every manifest: review_sha256 `c386b459…`, tool `f9280779…`, test `ce12809c…`.
- I did not independently re-derive the MIN_BLOB vs OWNERSHIP_OR_PLANE split. I relied on `verify()` (CPU re-derivation from the hash-bound bag) for it.

## 5. Cross-dataset (20 bags) — PASS
- The five `status_v2` trees contain 20 distinct IDs, each exactly once (0 duplicates, 0 missing). The set equals the preflight allowlist, with the two excluded bags (161417, 161924) absent.
- Unpaired frames: pilot 6 + b1 5 + bulk2 3 = **14**.
- All 20 recordings are `completed`.
- Frame statistics, per run (mean masks / mean eligible / mean points / e2e p50 / p95 s / cold start s):
  - pilot: 25.3 / 22.0 / 62.2k / 0.638 / 0.744 / 1.38
  - b1: 29.95 / 26.6 / 71.5k / 0.749 / 0.958 / 1.41
  - b2: 27.7 / 24.7 / 71.2k / 0.718 / 0.892 / 1.44
  - b3: 23.5 / 21.5 / 62.4k / 0.652 / 0.774 / 1.41
  - b4: 25.4 / 22.4 / 61.1k / 0.682 / 0.853 / 1.49
- The new runs lie within the pilot–b1 range. Max masks per frame is 33–39 versus 40 in b1. Deformable-fit p50 is 0.082–0.087 s and segmentation p50 is 0.030–0.031 s, the same as pilot/b1. Nothing anomalous. Timing scales with objects per frame, as expected.

## 6. Test suite — PASS
The prescribed command ended with `370 passed in 10.04s`, 0 skipped, exit 0.

## 7. Limitations to carry forward
Existing (all confirmed still true):
1. GPU outputs are not bit-reproducible.
2. NPZ byte hashes vary (zip timestamps).
3. The operator and the robot arm are masked as instances.
4. EXPOSURE_WARMUP frames (before 1 s) are flagged and kept.
5. `base` is not a matched rigid ablation.
6. b1 VRAM coverage was partial (354.8 of 540.75 s). The bulk2 coverage is ≥99.9%.

New:
- L7. Observed counts of TOO_FEW_POINTS are 1,191 and of NO_OBSERVED_POINTS 2,640 per variant out of 36,652 labels (3.2% and 7.2%). These labels carry masks but no SQ rows. Downstream users must filter on status, not on mask presence.
- L8. The driver `/tmp/pp_bulk2.py` (sha `475b1911…`) and the monitor `/tmp/pp_vram_mon.py` (sha `285f6975…`) live only in `/tmp`. The driver's stdout (launch-time pin check results) and its exact start/end timestamps were not archived. The run logs are single-line (72 B). Launch-time compliance is therefore verified from the driver code plus the resulting manifests and ledger, not from a saved pin-check transcript. Copy both scripts into the evidence folder.
- L9. HANDOFF was re-pinned to `29d186f6…` for the launches and is now `fc8e8d86…` after the append. Anyone checking the release pin table must use the snapshot or the prefix relation.
- L10. One fixed table plane is used per bag. Every bag took the plane from frame 31 (≈1.03 s) and the planes are near-identical across bags, so the assumption is a static camera and table.
- L11. The three unpaired bags have no depth at the frames named above. Those frames have an RGB and the true plane but no geometry (by design).
- L12. My schedule check re-implements the sampling rules independently, but reuses the producer's CDR/PNG decoding and `Bag` class. Colour decoding is therefore shared code. The comparison to the bag pixels is still an end-to-end identity check.
