# Session audit B — 2026-12-15

Follows the Agentic Engineering Protocol: [01 — Audit](../../Agentic-Engineering-Protocol/protocol/01-audit.md), the [audit report template](../../Agentic-Engineering-Protocol/templates/audit-report.md) and the [message record](../../Agentic-Engineering-Protocol/templates/message-record.md).

This is a **delta audit**. It builds on audit A of the same day, [vla_training/SESSION_AUDIT_2026-12-15.md](../../vla_training/SESSION_AUDIT_2026-12-15.md) (written about 10:45). It re-checks audit A's findings and covers what happened after it. For full detail on sessions that have not changed since, read audit A.

## 1. Context and scope

- **Audit:** A-2026-12-15-B, written 2026-12-15 at about 22:00 CST (UTC−6). All times are CST.
- **Auditor:** Claude session `139113f3` ("Session audit for thesis project"). It audits itself only in §3.4.
- **Objective:** for each session, find its purpose, what it tested, what it achieved and what blocks it.
- **In scope:** all 10 Claude Code transcripts for `thesis-project` (Dec 7–15), the session registry, git, and the files the sessions wrote.
- **Out of scope:** the Agents-host sessions from the Dec 7 audit (not reachable from this host), and cloud sessions (Remote Control is off).
- **Method:**
  - Listed live sessions and sent one read-only status request to the only live peer (§5).
  - Read the user prompts and main replies of every transcript with a script.
  - Re-ran the tests, checked git, the registry, leftover folders, and the first teleop episode (read-only).
- **Changes made:** none, apart from writing this file.

**Evidence labels:** `CONFIRMED` = re-checked by this audit today. `SUPPORTED` = good evidence, but not fully re-checked. `SELF-REPORTED` = claimed by the working session only. `CONFLICTING` = sources disagree. `SUPERSEDED` = replaced by a later record. `UNVERIFIED` = not checked or no access.

## 2. Capability map

| Interface | Operation | Status | Result and limits |
|---|---|---|---|
| Peer sessions (`ListAgents`) | Enumerate | VERIFIED | 1 live peer: `e9259d65`. Cloud sessions not listed (Remote Control off). |
| Peer sessions (`SendMessage`) | Message | VERIFIED | Request sent 21:51; reply received within 1 min (§5). |
| Transcripts (`~/.claude/projects/…`) | Inspect | VERIFIED | 10 files, 0.2–64 MB. Read by script, not in full. |
| Session registry (`~/.claude/sessions/`) | Inspect | VERIFIED | 6 entries; 2 live processes (this session, `e9259d65`), 4 stale. |
| Repository, `.venv`, GPU | Read and run tests | VERIFIED | Tests run (§6). |
| Teleop recordings outside `vla_training/` | Inspect | UNSUPPORTED | `../libero_custom_fullres/` and `../libero_custom_raw/` are not on this machine. |
| Agents host (Orchestrator, Dec 7) | Enumerate | UNVERIFIED | Not reachable from this host. |

## 3. Sessions

### 3.0 Summary

| # | Session | Dates (CST) | Purpose | State now | Main result | Blockers / open |
|---|---|---|---|---|---|---|
| 1 | `2799a7fa` SuperFlex merge (O3) | Dec 7 18:54 – Dec 8 12:45 | Vendor SuperFlex into `dsqvla/decomposition` | Done, pushed. No change since audit A | Parity with upstream; R3 accepted | R3 nits N2–N7 (optional) |
| 2 | `c19e8d8c` | Dec 10 15:11 | PointVLA feasibility, first try | Abandoned (stopped after 2 s) | None | — |
| 3 | `78b5e15d` | Dec 11 10:55 | PointVLA feasibility, second try | Abandoned (stopped after 2 s) | None | — |
| 4 | `3187ad8d` SQ action expert (feasibility) | Dec 11 11:07 – Dec 14 13:02 | Feasibility of superquadric injection; phase V (VLM training) plan | Idle. No change since audit A | Feasibility report v1.1 | **Phase V text lost from the report (F1, still open)** |
| 5 | `93957d2a` fork 1 | Dec 14 15:55 – 19:21 | Plan and build O4 | `SUPERSEDED` by #6 | O4 code, 232 tests | — |
| 6 | `fee29daa` fork 2 | Dec 14 19:22 – 22:00 | Finish O4, review R4, docs, architecture page | Done, **still not pushed** | O4 accepted with limits; 236 tests | 11 local commits; 9 review findings open |
| 7 | `0a2c9007` Genesis hello_world | Dec 13 11:35 | Fix a Genesis World script | Done. No change since audit A | Script runs | `simulation/` uncommitted |
| 8 | `b72eca03` audit (first try) | Dec 15 10:11 – 10:32 | Same audit task, into `vla_training/` | Stopped; read-only | None | Safe to archive |
| 9 | `e9259d65` VLA training audit + plan | Dec 15 10:31 – now | Audit A, then the O7–O8 training plan, then the teleop episode check | **Live, idle**; waiting for owner | Audit A; plan PLAN-DSQ-05 v1.2 (proposed); episode check | Plan approval; recorder fixes; Genesis demos (§3.2) |
| 10 | `139113f3` (this) | Dec 15 21:50 – now | This delta audit | Live | This file | — |

Sessions 4 → 5 → 6 are one line of work (5 is a fork of 4, 6 a fork of 5). Sessions 2, 3, 5 and 8 hold no unique work.

### 3.1 Sessions 1–8: no new activity

The transcripts of sessions 1–8 end before audit A was written; no session wrote new files since. Audit A's §3.1–3.8 still apply. The only new facts are the re-checks in §4.

### 3.2 VLA training audit and plan — `e9259d65` (new work since audit A)

**Purpose.** After audit A, the owner asked it to plan VLA training:
- **O7:** train the base policy that will be frozen, in two stages like DexVLA (first general robot data, then this robot with VLM fine-tuning).
- **O8:** fine-tune on the owner's Franka teleop demos, with subinstructions.

It also answered a design question and checked the first teleop episode.

**Tested**

| Test | Result | Label |
|---|---|---|
| Test suite on `o4-sq-policy` | 236 pass | `CONFIRMED` (re-run today, §6) |
| 20 old recordings | Camera topics only, no robot data | `SUPPORTED` (audit A checked all 20; not re-run) |
| First teleop episode: camera labels | `agentview` (serial …805) shows a moving close-up, so it is the wrist camera; `eye_in_hand` (…086) is the fixed head view. Labels and `role` fields are swapped. | `SUPPORTED`: the serials and roles match its report; `agentview` changes much more over time than `eye_in_hand` (pixel std 34.7 vs 17.3). Images not viewed by this audit. |
| Extrinsics | `null` for all 3 cameras | `CONFIRMED` |
| Wrist depth near 65 m | 9.1 % of `agentview_depth` pixels > 60,000 mm; 0 % in the other cameras | `CONFIRMED` (value); cause (wraparound) is inferred only, `UNVERIFIED` |
| Action rotation columns | Columns 4–6 are 0 for all 718 steps | `CONFIRMED` |
| Robot timing | 20 Hz (median step 50.0 ms); largest gap 340 ms | `CONFIRMED` |
| Camera frame rate | Colour mean 28.76 / 28.82 / 28.85 fps; worst 1 s window 24.81–24.82 fps (`fps_report.cameras`); 0 frames dropped. The separate `camera_fps` attribute (28.4 / 28.4 / 28.1) matches neither | `CONFIRMED` (see F14) |
| Stale `.lock` file | Holds pid 167217; that process is gone | `CONFIRMED` |
| Full-resolution video and raw robot log | Not on this machine | `UNVERIFIED` |
| Web research (DexVLA, DROID, Knowledge Insulation) | Used for the plan | `SELF-REPORTED` |

**Achieved**
- [PLAN_O7_O8_VLA_TRAINING_2026-12-15.md](../../vla_training/PLAN_O7_O8_VLA_TRAINING_2026-12-15.md): PLAN-DSQ-05. **Status: proposed; nothing approved, no work started.** Decisions D30–D40.
- Recommendation: **keep the DexGraspVLA expert** (130 M), not DexVLA's ScaleDP-H (1 B). Reasons: target-mask input fits the box → mask → superquadric pipeline; reviewed O4 work is kept; the thesis protocol names DexGraspVLA. The owner's move to cloud GPUs removed the memory argument but not the others.
- Owner decisions recorded: heavy training on cloud GPUs (RunPod), light runs local; teleop uploads allowed; data streaming preferred; head camera = fixed D435; PS4 teleop, 3 RGB-D cameras, about 70 episodes.
- Memory file `compute-policy.md`.
- Nothing committed. All its files are untracked.

**Blockers / open (owner)**
- Approve the plan and decide D30–D40 (for example: VLM tuned separately or jointly; how subinstructions reach the policy; cloud GPU type, region and spend ceiling).
- Fix the recorder before recording many more episodes: camera serial mapping, extrinsics calibration (head camera to robot base; hand-eye for the wrist). Minor: invalid depth should be 0, controller label says "DualShock 3", stale lock file.
- Copy the full-resolution and raw folders of the first episode into `vla_training/` so they can be checked.
- Genesis demo generator: not started; still the critical path. The plan leaves it to a separate plan.

**Write ownership (self-reported, matches the transcript):** only its two files in `vla_training/` and its scratchpad. The `.hdf5` and `.lock` are the owner's.

### 3.3 First audit try — `b72eca03`

Same task as audit A; stopped by the owner after about 20 s at 10:11, then it answered audit A's message at 10:32. Read-only, no files. `CONFIRMED` from its transcript (no Write or Edit calls). Safe to archive.

### 3.4 This audit — `139113f3`

Wrote this file only. Its read-only work: §4 re-checks, §5 message, §6 checks.

## 4. Findings

### 4.1 Audit A findings, re-checked

| ID | Finding (short) | Status today | Label |
|---|---|---|---|
| F1 | Phase V text lost from [FEASIBILITY_SQ_INJECTION_2026-12-11.html](../../code_review/FEASIBILITY_SQ_INJECTION_2026-12-11.html) | **Still open.** 0 matches for "QLoRA", "FailBench", "D27". Recoverable from transcript `3187ad8d` | `CONFIRMED` |
| F2 | Decision numbers D25/D27 collide | Still open (depends on F1). The new plan uses D30–D40, which avoids new clashes | `SUPPORTED` |
| F3 | No demos with actions | **Partly resolved.** The first real teleop episode has joint states, gripper width and actions. Genesis demos still do not exist | `CONFIRMED` (episode) |
| F4 | O4 work only on a local branch | Still open: `main..o4-sq-policy` = 11; no remote branch | `CONFIRMED` |
| F5 | Injection placement undecided | Still open; needs a trained base | `SUPPORTED` |
| F6 | VLM "done" check unreliable | Still open; not measured | `SELF-REPORTED` |
| F7 | Stage 2 says Genesis, Stage 3 (DPPO) says Isaac Sim | Still open (protocol lines 67 and 83) | `CONFIRMED` |
| F8 | Live loop → policy input link missing | Still open | `SELF-REPORTED` |
| F9 | Leftover `~/arch_prof/`, `~/snap/firefox/common/dsqvla-gif-profile/` | Still there | `CONFIRMED` |
| F10 | Uncommitted owner work | Still uncommitted; `vla_training/` and the empty `calibration/` are new untracked folders | `CONFIRMED` |

### 4.2 New findings

| ID | Finding and impact | Evidence | Label | Action, owner |
|---|---|---|---|---|
| F11 | **Teleop camera labels are swapped.** `agentview` holds the wrist camera and `eye_in_hand` the head D435. Training on these labels would feed the wrong view to the policy. | HDF5 `cameras` attribute; peer's image check | `SUPPORTED` | Owner: fix the serial mapping in the recorder; note which episodes need relabelling |
| F12 | **No camera extrinsics.** Without the head camera's pose to the robot base, Genesis cannot copy the camera, and superquadrics cannot be put in the robot frame. Hard to recover later. | `extrinsics: null` ×3 | `CONFIRMED` | Owner: calibrate once per session before recording more (this may be what `calibration/` is for) |
| F13 | **Invalid wrist depth stored as about 65 m** in 9.1 % of pixels. Superquadric fits on this depth would see false far points. | Depth values | `CONFIRMED` (value), cause `UNVERIFIED` | Owner: store invalid depth as 0 |
| F14 | **Recorder writes two frame rates that disagree.** `fps_report` gives colour means of 28.76–28.85 fps (these match frames ÷ duration) and a worst 1 s window of 24.8 fps. The demo attribute `camera_fps` says 28.4 / 28.4 / 28.1, by an unknown method. No frames were dropped, so the impact is small. *Correction:* the first version of this row called the peer's 24.8 fps a conflict. That was this audit's error: it read `fps_min` (29.5) as a measurement, but it is the recorder's pass threshold. The peer's numbers are right (AUD-003). | `fps_report`, re-read after AUD-003 | `CONFIRMED` | Owner: check how the recorder computes `camera_fps` |
| F15 | **Plan version line was stale.** The ID line said "v1.1" while the notes said v1.2. **Resolved:** `e9259d65` fixed it after AUD-002; the line now reads v1.2. | Plan header, re-read | `CONFIRMED` | None |
| F16 | **Four stale registry entries.** Registry files for pids 20431 (`0a8697a2`, no transcript), 5187 and 9035 (`2799a7fa`), and 5437 (`93957d2a`) remain; all processes are gone. Harmless. | `~/.claude/sessions/`, `ps` | `CONFIRMED` | None needed |
| F17 | **Two audits of the same day live in two places** (`vla_training/` and `calibration/`). Readers may find only one. *Update 2026-12-15: the owner moved this file to `scripts/calibration/`; links fixed.* | This file | `CONFIRMED` | Owner: keep both, or move this one next to audit A |

## 5. Message record

| Field | Value |
|---|---|
| Message ID and type | AUD-001, request |
| Sender → recipient | `139113f3` → `e9259d65` ("Session audit for VLA training"), direct `SendMessage` |
| Sent | 2026-12-15 21:51 CST |
| Content | Read-only status: purpose, tests, results, blockers, write ownership. No actions asked. |
| Received / understood | Reply at about 21:51; it changed nothing to answer |
| Outcome | Its claims match its transcript and the checks in §3.2. F14 and F15 were raised and closed in AUD-002/003 (below). Reply is `SELF-REPORTED` where not re-checked |
| Coordinator delta | None: no change to scope, ownership or approvals |

**Follow-up messages**

| ID | Direction and time | Content | Outcome |
|---|---|---|---|
| AUD-002 | `139113f3` → `e9259d65`, about 22:00 | Evidence: F14 and F15 | Received |
| AUD-003 | `e9259d65` → `139113f3`, about 22:05 | F14: 24.8 fps is `min_window_fps`; 29.5 is a threshold. F15: fixed in its own file | Both checked and `CONFIRMED`; F14 corrected, F15 resolved |

## 6. Checks run today

| Check | Result |
|---|---|
| `env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=$PWD .venv/bin/python -m pytest -q dsqvla/tests scripts/tests` on `o4-sq-policy` (`0468b88` + uncommitted owner edits) | **236 passed**, 25.6 s |
| `git rev-list --count origin/main..main` / `main..o4-sq-policy` | 0 / 11; branches: `main`, `o4-sq-policy`, `origin/main` only |
| GPU memory | 96 MiB of 12,282 MiB used (free) |
| First teleop episode, read-only | 718 steps, 36.2 s, `success: True`; see §3.2 |

## 7. Where things stand

**Ready:** perception (FastSAM, SuperFlex rigid and deformable); VLM task layer (untuned); policy code (expert, injector, block and camera options; 236 tests); a training plan (proposed); one real teleop episode with robot data.

**Blocking order (updated from audit A):**
1. Fix the recorder (F11, F12, F13), then record the about 70 teleop episodes.
2. Genesis environment and scripted demos (Franka, objects, fixed camera matching the calibrated D435).
3. Approve the training plan (D30–D40) and the cloud budget.
4. Live loop → policy input link (F8).
5. Base training, then the skip-block test including early blocks (F5).
6. Injector training, simulated grasp tests, DPPO (simulator per F7), Franka tests.

## 8. Decisions for the owner

1. Fix the recorder's camera mapping and calibrate the cameras before recording more episodes (F11, F12)?
2. Approve PLAN-DSQ-05 and decide D30–D40?
3. Push `o4-sq-policy` or merge it into `main` (F4)? It is still the only copy.
4. Restore phase V into the feasibility report from transcript `3187ad8d` (F1, F2)?
5. Genesis or Isaac Sim for DPPO (F7)?
6. Archive sessions 2, 3, 5 and 8? None holds unique work.

## 9. Addendum (2026-12-16): recorder analysis

The owner ran this session's recorder-analysis prompt (kept outside the repo) with an agent that has the confidential recorder code. Its answers are `SELF-REPORTED`: this audit can't read that code. The rows above are unchanged.

| Finding | What the recorder analysis says | New label |
|---|---|---|
| F4 (rotation actions zero) | Teleop never commands yaw; joint 7 is stored separately | `SELF-REPORTED`, explained |
| F11 (camera labels swapped) | The current config maps the serials correctly; the episode came from an older config (inferred) | `SUPPORTED` swap, cause `SELF-REPORTED`. Still check by image |
| F12 (extrinsics null) | Extrinsics are optional config, not set; no calibration code exists | `SELF-REPORTED`, explained. Fixed by PLAN-DSQ-06 |
| F13 (65 m depth) | The current code can't write it; another build, the device or video decoding are suspected | Cause still `UNVERIFIED` |
| F14 (two frame rates) | `camera_fps` is a live mean of the last 90 colour frames; `fps_report` covers the episode. Use `fps_report` for claims | `SELF-REPORTED`, explained |
| Controller label "DS3" | A fixed old label; the controller is a PS4 DualShock 4 | `SELF-REPORTED` |
| Leftover `.lock` file | Never deleted, by design; harmless after the process ends | `SELF-REPORTED` |

**F13, later the same day.** The owner confirms the 65 m values are in the HDF5 itself. This audit re-read the depth: most values above 60,000 mm sit between 65,391 and 65,402 (signed: −134 to −145 mm), and 54,555 pixels are exactly 65,535. So a negative depth was wrapped into `uint16`. That points to a build other than the code the recorder agent read. Value pattern `CONFIRMED`; cause `UNVERIFIED`.

