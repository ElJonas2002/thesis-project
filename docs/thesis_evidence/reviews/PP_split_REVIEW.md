# R-PP3 independent review: O3-PP Step 3 split and case inventory

**Verdict: GO (ACCEPT-WITH-LIMITS)** for accepting Step 3 as the dev/held-out split and case-candidate inventory. This is data hygiene only. It is not a result and does not authorize G1, inference, training or action-expert reuse.

Contract `O3_PP_STEP3_SPLIT.md` sha256 `5dde20e0…c64` (section 12 governs). Reviewer did not plan or build Step 3. CPU only, offline; no bag, no `verify()`, no model signal, no executor file edited.

## Must-fix items
None.

## What I checked

1. **Pins.** Handoff, SPLIT_MANIFEST, CASE_MANIFEST, ELIGIBILITY csv, three scripts and SHA256SUMS all match the pinned hashes; `sha256sum -c SHA256SUMS` clean. All five status indexes and source indexes match the contract and accepted hashes (checked before the build was frozen).
2. **Membership, ranking, B1 (from my own pre-registered baseline, made before reading output).** Groups: 10 groups of two takes each, one raw prompt per group. Ranking by the declared sha256 rule matches every published candidate (lift rank 5 `80ada53e…`, B1 true; pick-and-place rank 2 `25984b27…`, B1 true; earlier ranks fail B1). Held-out = lift cyan/purple, pick-and-place cyan-on-coffee-cup/lime-near-glove (153718, 154831, 155732, 160618, 161218, 161302, 161753, 161844); dev = the other 12. Exactly equal to my baseline.
3. **Frame candidates.** Recomputed from the status_v2 manifests (stride 5 positions from the first eligible position, skip without substitution, cap 12): all 239 candidates (dev 143, held-out 96) match exactly, per recording and frame number. 161053 gets 11 as expected.
4. **Lift windows.** Recomputed with non-overlapping tiling from each run's earliest unused position, ending at the first span >= 3.0 s, runs broken at warmup/unpaired/empty-mask and gaps > 0.5 s: all 37 windows (dev 24, held-out 13: 161218 4, 161302 3, 161753 4, 161844 2) match exactly. Per window: every adjacent gap in (0, 0.5 s], span >= 3.0 s, window stops at the first frame that reaches 3.0 s, distinct colour message ids, no warmup/unpaired/empty-mask flag. Pick-and-place has no windows, as intended.
5. **Labels.** All 276 cases: `target_confirmed=false`, `success_or_completion_label` null, windows `time_local_annotation=false`. Owner `grasp_ok`/`done_ok` live only in the split manifest, not on cases. Notes state no evaluator-ready labeled dataset.
6. **Artifacts.** All 2,523 artifact records referenced by cases rehash correctly (0 mismatches).
7. **Leakage.** I recomputed hash duplicates over all 6,618 manifest artifact records: 0 duplicate `rgb.png`, 0 duplicate `perception.npz`, 0 shared groups, 0 shared recordings. One `superquadrics.npz` hash (`39c1c2b5…`) is shared by four recordings' frame 0 (154831, 160618, 161218 held-out; 155537 dev). These are warmup + EMPTY_MASK frames with zero shape rows, are not in any case (cases start at frame 31 or later), and are correctly reported as empty-geometry byte identity, not a repeated observation. Benign; no action needed.
8. **Reproducibility.** Rebuilt in `/tmp` (about 11 s): all 8 generated files are byte-identical to the frozen ones. The 9 tests pass (run on a /tmp copy so the frozen folder was not touched) and `audit_split.py` returns ALL PASS. Folder contents unchanged (16 files plus this review).
9. **Forbidden signals.** READ_LEDGER lists only allow-listed inputs; no `.db3`, V2/V3/D0/G1/smoke or prediction path; the builder does not import torch/ROS/network modules.

## Observations (not blocking)

- Eligibility also requires `masks > 0`. This only removes the 14 unpaired frames and 4 empty-mask frames already excluded by flags, so totals follow the contract (2,074 eligible frames; 2,206 sampled, 14 unpaired, 120 warmup). It is a redundant guard, not a rule change.
- "Advance one position" in section 12 was read as non-overlapping tiling (next window starts after the previous window's last frame). This is the natural reading, consistent with "earliest unused position", and is disclosed; the owner may want it stated explicitly in the thesis.
- `audit_split.py` is by the same author as the builder, so it is not independent. My separate recomputation above covers that gap.
- `verify()` was not rerun by design (opens bags); reliance on the pinned REVIEW_BULK2/REVIEW_ADDENDUM2 replay is stated in the handoff.

## Limits that must travel with the split (and are honestly stated in the handoff)

- One 55-minute session on 2026-11-30; shared objects, camera and lighting across dev and held-out. The held-out set is within-session and **not independent**. Both takes of a scenario are in the same set, but nothing claims visually disjoint scenes or shared-session independence.
- Small N: 2 takes per scenario, 4 held-out recordings per task (8 held-out total, 13 held-out lift windows). Report counts with per-recording denominators; no statistical or generalization claim.
- Owner `grasp_ok`/`done_ok` are recording-level, unverified by a second checker, used for B1 only. Windows and frames carry no success label.
- Held-out media exposure is **UNVERIFIED, not clean**: only ID-reference scanning was possible. All 20 recordings were processed and seen by humans during producer review; similar objects/scenes appear in earlier development media.
- Masks are unprompted FastSAM output including hands/body; no operator labels. Candidates with an OK label per variant are not target-confirmed.
- Held-out prompts must not be used in dev prompt libraries, few-shot text or tuning. Any re-split after results invalidates dependents and needs a new contract version.
- 161844 (held-out) has 6 unpaired frames and shorter runs (2 windows); kept by rule, not swapped.

## Not claimed
No validation, significance, generalization, G1/V3/V2 readiness or action-expert authorization.

## Self-hash
This file's sha256 cannot be embedded in itself; it is recorded in the message to the Orchestrator and can be obtained with `sha256sum Orchestrator/evidence/PP_SPLIT/REVIEW.md`.
