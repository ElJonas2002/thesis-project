# R-PP4-LABELS — independent pre-inference label review

**Review date:** 2026-12-01  
**Scope:** owner’s completed PP4 Step 4 development-label snapshot only; no model inference, GPU, network, installs, commits, or owner-data edits.  
**Disposition: BLOCKED.** The export is structurally complete, but disputed/unobservable labels require owner adjudication; three claimed ≥3 s lift positives have witness intervals shorter than 3 s; and this review had a held-out-identifier scope incident (no held-out media was opened). **Do not run inference from this bundle on the strength of this review.** This is a label/data gate only, not a GPU or inference release.

## Evidence and integrity

- Frozen export: `working/exports/pp4_labels_export_20261201T223017Z_h2626_5b09fcd5.json`, SHA-256 `5b09fcd55965af587526c8e413b361aae3e5ff88a36ecdde3a95fdab056ad9b5`.
- Read-only owner DB: `working/pp4_labels.sqlite3`, SHA-256 `0860e8a3149a9c3659222cb5846ab89373833161d1ecf87fad2d58335de79ed5` at review start (hash rechecked after writing; see handoff). DB contents were not queried or changed.
- `CASE_MANIFEST.json` SHA-256 `1518298c6c88124bf1302319f6eca31d4160482f713e8fa162dde2cb20e9256e`; `SPLIT_MANIFEST.json` SHA-256 `99449dd09ba2083b6f65079fc3a066b3969cb7a3e08a70b7eab63a74e39aa239`. Both equal the snapshot’s source pins.
- Contract SHA-256 `d691671a977bcaac09ab1251d872ba1c5958c512e17e74b5426c7e25abd0bca9`; approved UI review SHA-256 `8d2c6bcdb374d6de5403b1a284208c13a3eeb54bb58046110af16651f2b4bc6e`.
- Export schema/protocol: `PP4_LABELS_EXPORT_v1` / `PP4_LABEL_PROTOCOL_v1`; export warnings `0`; 167 case records, 464 frame records, 24 window records (655 current records) and 2,626 history rows.
- All 167 cases have owner disposition `labeled`; all 464 frame records and 24 window records are `reviewed`. All record keys match the case/frame/window inventory. IDs are unique; no duplicate RGB hashes among the 464 dev RGBs. The 12-recording dev membership matches the export; case/task counts are 72 `pick_and_place` + 71 `lift` frame cases and 24 lift windows. Each dev recording’s exported task kind agrees with its dev split group.
- History checks: unique contiguous sequence IDs; each record’s revision chain starts at 1 and is contiguous; latest history data/provenance match the current record; no out-of-inventory history keys or duplicate request IDs. Owner identity/session/tool provenance is present (`prior_exposure`: “I recorded them.”; two sessions; pinned tool SHA). The export’s per-record `review` fields are blank (`reviewer_id`, `method`, `disposition` are null); this independent review is external and does not alter the owner snapshot.
- All 534 case-frame references resolve to the 464 unique exported frames (70 repeated references, reused by design). The 143 frame cases each reference one frame; 17 windows contain 16 frames and 7 contain 17 (391 window-frame references). All window frame IDs, source timestamps, and frame numbers are strictly increasing and agree with the exported window summaries. Spans are 3.001952454–3.185017444 s; adjacent gaps are 0.166559754–0.202855666 s.
- Source RGB verification used only `rgb.png` files reached from dev rows in the source manifests. All 464 unique RGB SHA-256 values match both the dev manifest artifact pins and export; frame number, colour timestamp/message, position, dimensions, and record identity also match. No held-out media/source artifact was opened, hashed, previewed, or followed by path.
- Schema/bounds check: all boxes are finite numeric original-image `xyxy` with positive area and within 640×480; absent/box and visible/count/box consistency is structurally valid. No malformed box, duplicate case/frame key, broken reference, or window-order error was found. One intentionally unknown object multiplicity is retained as `match_count=null`, `exhaustive=false` (see below); it is not treated as a zero or an exhaustive match.

## Visual audit and findings

All **464 unique allowed dev RGB frames** were visually inspected in sorted recording/frame order using temporary contact sheets that overlaid only the owner’s object/target boxes and printed the owner’s frame truth for comparison. No depth, geometry, masks, perception files, model output, or recording-outcome labels were opened. The temporary sheets were outside the repository and removed after review.

1. **Potential partial task object invalidates the “absent, exhaustive” run.** In recording `20261130_161447`, all 65 unique frames are labeled object `absent`, count 0, exhaustive=true. Each raw RGB shows a small dark object/fragment cut off at the bottom-right edge. The RGB alone cannot establish whether it is the requested black glove or an unrelated item; therefore exhaustive absence is not visually verifiable. This affects the 12 standalone cases listed below and all four windows from this recording. Keep these out of scored object-absence and lift denominators until the owner adjudicates the identity/visibility; do not convert the windows’ object absence into `lift_ge_3s=false`.
2. **Three positive lift labels fail their own witness-duration evidence.** The owner marked `20261130_160951:window:228-318`, `20261130_161644:window:233-323`, and `20261130_162123:window:324-414` as `lift_ge_3s=true`, but the exported start/end witnesses are separated by only **0.600 s**, **1.411 s**, and **2.202 s**, respectively—each below 3.0 s. The containing windows themselves span about 3 s, but the selected witnesses do not substantiate the claimed interval. Preserve as disputed and request owner adjudication; do not silently substitute other endpoints.
3. **One further positive window has unresolved object-match multiplicity.** In `20261130_161644:window:329-419`, constituent frame 341 has a visible boxed coffee cup but `match_count=null` and `exhaustive=false`. This is correctly unknown rather than an exhaustive unique match; exclude the window from object-match scoring and adjudicate referent/multiplicity before using the positive lift truth as a scored object-specific claim.
4. **The single drop-positive claim is not observable in the sampled RGB.** `20261130_161053:window:228-318` marks `drop_observed=true` at frame 282. The inspected frame 276 and frame 282 both show the mug at rest on the table; still samples do not reveal a drop transition. The “drop” positive is disputed/unscorable from this sample evidence. The window’s separate `lift_ge_3s=false` claim can remain a candidate sampled-window negative; do not use it as drop-positive evidence without owner adjudication.
5. **Original placement wording is not the supported predicate.** The 72 pick/place frame records cover the original relations “above”, “near”, and “in front of” (24 frame cases each); all owner `original_task_relation` values are false and all `rests_on_target` values are false. RGB-only review cannot certify the 3D/metric semantics of those original relations. Do not equate any of them to `rests_on_target`. The supported `rests_on_target` field has no positive instance (0/72), so it is negative-only evidence, not placement-success coverage or episode truth.
6. **Frame facts are not episode outcomes.** Owner `held` is true on 133 of 464 frame records and false on 331; 65 false values coincide with the unobservable/possibly partial object in `20261130_161447`. `off_surface` is true on 74/464. These are sample-level facts, not `grasp_outcome` episodes. There is no explicit episode-level grasp-result label; do not count repeated frames as independent positive/negative grasp episodes.
7. **Multiplicity/category coverage is incomplete.** Across 464 RGBs, object labels are: 398 visible, count 1, exhaustive; 65 absent, count 0, exhaustive (all from the disputed recording above); and 1 visible but count unknown/nonexhaustive (frame 341). There are zero multiple-match object frames. For the 72 pick/place frame cases, destination labels are 60 visible single matches and 12 absent (all 12 in `20261130_160301`); there are zero multiple destination matches. Thus there is no several-match scene diversity; object absence is represented by only one disputed recording, and destination absence by one recording. The target-absent labels in `20261130_160301` match the reviewed RGB, but do not imply placement failure/success.
8. **Owner marked no uncertainty at case level.** No case is `unsure` or `excluded`; all are `labeled`. The export has one explicit unknown multiplicity frame, but the disputed absence and witness/drop concerns are not recorded as unsure. Independent exclusions below are review-only and do not rewrite owner labels.

## Per-recording coverage

Counts below are owner annotations over unique sampled RGBs (frame facts remain frame-level). `Obj V1/A/U` = visible unique exhaustive / absent / visible but multiplicity unknown. Target counts apply only to pick/place frame cases; `—` is not a target task. Lift truth is owner window labels before review exclusions.

| Dev recording | Frame/window cases | Unique RGBs | Obj V1/A/U | Target visible/absent | Held T/F | Off-surface T/F | Lift windows T/F; drop+ | Review note |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 20261130_153437 | 12 / 0 | 12 | 12/0/0 | 12/0 | 0/12 | 0/12 | — | “above”; no positive original relation or rests-on |
| 20261130_154226 | 12 / 0 | 12 | 12/0/0 | 12/0 | 0/12 | 0/12 | — | “near”; no positive original relation or rests-on |
| 20261130_154347 | 12 / 0 | 12 | 12/0/0 | 12/0 | 0/12 | 0/12 | — | “in front of”; no positive original relation or rests-on |
| 20261130_155537 | 12 / 0 | 12 | 12/0/0 | 12/0 | 2/10 | 0/12 | — | “above”; frame facts only |
| 20261130_155908 | 12 / 0 | 12 | 12/0/0 | 12/0 | 3/9 | 2/10 | — | “near”; frame facts only |
| 20261130_160301 | 12 / 0 | 12 | 12/0/0 | 0/12 | 0/12 | 0/12 | — | “in front of”; destination absent; relation truth not inferred |
| 20261130_160951 | 12 / 4 | 65 | 65/0/0 | — | 35/30 | 20/45 | 2/2; 0 | one positive witness is only 0.600 s |
| 20261130_161053 | 11 / 3 | 50 | 50/0/0 | — | 12/38 | 0/50 | 0/3; 1 | drop-positive claim unobservable in sampled stills |
| 20261130_161447 | 12 / 4 | 65 | 0/65/0 | — | 0/65 | 0/65 | 0/4; 0 | all object-absent/lift-negative claims require adjudication |
| 20261130_161534 | 12 / 4 | 65 | 65/0/0 | — | 0/65 | 0/65 | 0/4; 0 | sampled negatives only |
| 20261130_161644 | 12 / 4 | 66 | 65/0/1 | — | 35/31 | 24/42 | 2/2; 0 | one short witness; other positive includes unknown count frame 341 |
| 20261130_162123 | 12 / 5 | 81 | 81/0/0 | — | 46/35 | 28/53 | 2/3; 0 | one positive witness is only 2.202 s |
| **Overall** | **143 / 24** | **464** | **398/65/1** | **60/12** | **133/331** | **74/390** | **6/18; 1** | owner truths; review exclusions below |

## Explicit prospective scored/excluded inventory

No model cases were run: **actual inference-scored inventory = 0**. `case_inventory.csv` is the complete explicit one-row-per-case inventory (167 rows) with category-specific review dispositions and notes; SHA-256 `c04a24e89b8d036391ef4fb0709345f240459a9f3b657b2864d969413adaade5`.

If the disputed records are resolved and a later freeze is independently accepted, the current evidence supports only this **provisional** scope:

- **Object matching on standalone frame cases:** 131 candidate cases (all visible single/exhaustive owner labels) and **12 excluded pending adjudication** (`20261130_161447:frame:(31, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330, 360)`). These 12 are not accepted as confirmed absences. The complete IDs are in the CSV.
- **Destination matching:** 72 candidate frame cases; 60 visible single-match and 12 absent, with no multiple matches. This is a one-recording absence stratum and cannot satisfy several-match diversity.
- **Frame-level held/off-surface:** 131 candidate frame cases; the same 12 object-unobservable cases excluded. These facts do not create grasp episodes.
- **Original task relation:** 72 excluded from relation-success scoring until an explicit, defensible relation rubric exists. `rests_on_target` has 72 owner negatives and zero positives; negative-only coverage.
- **Lift ≥3 s:** of 24 windows, **16 provisional candidates** (2 owner-positive windows with ≥3.0 s witnesses and 14 owner-negative windows with visible task objects); **8 excluded**: four `20261130_161447` windows with unobservable task-object presence; three positive windows with <3 s witnesses; one positive window with unknown object multiplicity. Candidate positives are only from two recordings and are sampled evidence, not continuous video. The exact window IDs and dispositions are in the CSV.
- **Drop:** zero confirmed positive windows from the permitted sampled RGB. One owner-positive drop case is disputed; four absent-object windows are unscorable. Nineteen owner-negative drop labels remain candidates, but no drop-positive coverage is established.
- **Grasp outcome / placement episodes:** no episode-level scored labels in the export. Do not substitute frame facts or relation snapshots.

The full predeclared diversity requirements are not met: no multiple-match examples, no positive `rests_on_target`, no supported original-relation positives, no verified drop positive, no episode-level grasp/placement outcome labels, and insufficiently adjudicated lift positives. Removal is not covered. The 12 recordings are one session with shared objects/camera/lighting; windows are correlated; prior exposure to development media is not independently verified. These data do not establish generalization.

## Owner adjudication required before any scored use

1. Review the possible bottom-right partial object in all 65 frames from `20261130_161447`; determine whether it is the requested object, partially visible, or absent. Until then, exclude all 12 standalone frame cases and all four windows from the affected object-absence/lift scoring. Do not infer failed grasp from disappearance.
2. Resolve `20261130_160951:window:228-318` (0.600 s), `20261130_161644:window:233-323` (1.411 s), and `20261130_162123:window:324-414` (2.202 s). Either provide owner-authored valid sampled witness endpoints separated by at least 3.0 s, relabel as unknown/negative under the protocol, or exclude; do not patch labels to fit a desired outcome.
3. Adjudicate the coffee-cup referent/multiplicity at frame 341 in `20261130_161644:window:329-419`; preserve unknown if exhaustive identity cannot be established.
4. Clarify the claimed drop in `20261130_161053:window:228-318` with evidence actually visible in allowed samples; otherwise set it unscorable for drop. No continuous event may be inferred across sample gaps.
5. Keep original “above/near/in front of” truth separate from `rests_on_target`; if these original tasks will be scored, define/approve a rubric and evidence adequate to support it before inference.
6. Resolve this review’s held-out-identifier scope incident with the Orchestrator; a fresh independent review session without the exposed metadata is the conservative route.

## Scope incident / limitations

I inadvertently opened `Orchestrator/evidence/PP_SPLIT/MEANINGFULNESS.md` and `LEAKAGE_REPORT.md`, and emitted a summary of all-set split group metadata while inspecting the split manifest. Those documents/output included held-out recording/group identifiers. **This violated the instruction not to read held-out identifiers beyond dev membership IDs.** I did not open, hash, preview, or follow any held-out media/source artifact or path, and no held-out image entered the visual atlas. No held-out identifier is reproduced in this report. Because the no-identifiers boundary was breached, this is not a clean blind audit and the label gate remains BLOCKED even apart from the label findings. The Orchestrator should decide whether a fresh reviewer/session is required.

Other limits: the review uses sampled RGB only; a still cannot establish unseen motion, contact, force, or uninterrupted motion between samples. No claim is made about ROS runtime, model behavior, GPU readiness, manipulation success, or inference configuration. No inference-time prompt/configuration statement is made. The approved UI review is not evidence that these labels are semantically correct.

## Reproducible methods and commands

Run from the repository root; all commands are read-only and use only the frozen export, the two manifests, and dev `rgb.png` artifacts. Do not open the owner `server.log` or any non-dev media.

```bash
sha256sum \
  'Orchestrator/Workers Plans/O1_PP4_BLIND_LABELS_DEV.md' \
  Orchestrator/evidence/PP4_UI/REVIEW.md \
  Orchestrator/evidence/PP4_LABELS/working/exports/pp4_labels_export_20261201T223017Z_h2626_5b09fcd5.json \
  Orchestrator/evidence/PP_SPLIT/CASE_MANIFEST.json \
  Orchestrator/evidence/PP_SPLIT/SPLIT_MANIFEST.json
```

The structural audit used Python 3.12 `json`, `hashlib`, `pathlib`, `collections`, and `math`: compare the two source-file hashes to export pins; filter each source manifest to `set == 'dev'` before taking frame artifact paths; hash the unique dev RGB files; compare manifest, export, and `(recording_id, frame_number)` identities; check record and history keys/revisions, finite in-bounds `xyxy`, exhaustive visibility/count/box semantics, case/window membership, ordered frame numbers/timestamps, window summary spans/gaps, and witness timestamp deltas. Only `rgb.png` bytes were opened. The temporary visual contact sheets were generated from those allowlisted dev paths, with exported manual boxes overlaid, and inspected once across all 464 unique frame IDs; temporary files were removed after review.

The critical witness check can be reproduced directly from the pinned export by joining `cases[].frame_ids` to `frames[].frame_id`, then looking up `records.window[case_key].data.witness_start_frame_id` and `witness_end_frame_id`; compute `(end.colour_ns - start.colour_ns)/1e9`. For the three listed cases the results are 0.600, 1.411, and 2.202 seconds, all below the protocol threshold of 3.0 s.

## Final decision

**BLOCKED — label/data gate not accepted.** Preserve the owner snapshot unchanged. Obtain the adjudications above and resolve the scope incident before any inference. This review does not grant GPU, model, or inference permission.
