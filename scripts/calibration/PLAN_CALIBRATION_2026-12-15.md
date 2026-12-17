# Master plan — camera extrinsic calibration (head and wrist)

Follows the Agentic Engineering Protocol: [02 — Planning](../../Agentic-Engineering-Protocol/protocol/02-portfolio-planning.md) and the [master plan template](../../Agentic-Engineering-Protocol/templates/master-plan.md). Input audit: [SESSION_AUDIT_2026-12-15_B.md](SESSION_AUDIT_2026-12-15_B.md) (findings F11–F13).

- **Plan ID, version, date:** PLAN-DSQ-06, v1.3, 2026-12-16 (v1.2: 2026-12-16; v1.1: 2026-12-15). **Status: approved by the owner on 2026-12-15. W9.1 done (§10); W9.2 code done, lab dry run next (§12); W9.0 with the owner.** v1.1 adds the change note in §10; the v1.0 text above it is unchanged except where marked.
- **Objectives:**
  - **O9 (priority 5/5):** pose of the fixed head camera in the Franka base frame, `T_base_head` (eye-to-hand calibration).
  - **O10 (priority 4/5):** pose of the wrist camera in the Franka flange frame, `T_flange_wrist` (eye-in-hand calibration).
  - **Use:** build the Genesis scene with the same two cameras. Put superquadrics in the robot frame.
- **Scope:** two cameras only. The lateral camera (serial 819112071248) is removed from the setup and from Genesis.
- **Non-goals:**
  - intrinsic calibration beyond a check (see D-C5);
  - robot kinematic calibration;
  - the Genesis task scene itself (objects, table, demos);
  - recorder changes, which the owner makes.
- **Decision owner:** the project owner (you). This session plans, builds the offline tools and analyses data. It does not move the robot.

## 1. Baseline (measured today)

| Fact | Value | Label |
|---|---|---|
| Head camera | D435, serial **927522073086**. In the first episode it is wrongly stored as `eye_in_hand` (F11) | `SUPPORTED` |
| Wrist camera | Serial **926522071805**, stored as `agentview` (F11). Model not recorded | `CONFIRMED` (serial); model `UNVERIFIED` |
| Extrinsics | `null` for all cameras | `CONFIRMED` |
| Factory intrinsics, colour 1920×1080 | Head: fx 1381.5, fy 1382.2, cx 967.4, cy 535.7. Wrist: fx 1378.2, fy 1379.1, cx 980.7, cy 542.3. Distortion coefficients all 0 | `CONFIRMED` (from the HDF5) |
| Robot frames | Base `panda_link0`; TCP `panda_hand_tcp` = flange · Rz(−45°) · 0.1034 m along z | `CONFIRMED` |
| Forward kinematics | Franka DH table (Craig convention, flange d = 0.107 m) plus the TCP offset reproduces the recorded `ee_pos`/`ee_ori` over all 718 steps with **0.000 mm and 0.000°** error. So the flange pose can be computed from the recorded joint angles. `ee_ori` is a rotation vector | `CONFIRMED` (script run today) |
| Genesis Franka MJCF | `hand` = `link7` + 0.107 m along z, rotated −45° about z. So the flange is `link7` + 0.107 m along z, with no rotation | `CONFIRMED` ([panda.xml:210](../../simulation/robots/franka_emika_panda/panda.xml#L210)) |
| Genesis 1.5.1 camera | Pinhole: a single focal length from the vertical FOV, **principal point fixed at the image centre**. `attach(link, offset_T)` mounts a camera on a link. Camera axes are the **OpenGL convention** (y and z flipped against OpenCV) | `CONFIRMED` (installed source, `genesis/vis/camera.py`) |
| ChArUco board in the lab | calib.io, 11 × 8 squares, 24 mm squares, 18 mm markers, `DICT_4X4_50`, `legacy_pattern=true` | `SUPPORTED` ([MULTICAM_SESION.md](../../.github/skills/project_context/MULTICAM_SESION.md)) |
| Earlier calibration code (Oct, two cameras) | [calibration_utils.py](../../src/intel_realsense/intel_realsense/calibration_utils.py): board detection, IPPE + LM pose, pose averaging, depth check. **22 tests pass** today. It is git-ignored (`/src/`) | `CONFIRMED` |
| Lessons from October | Rotation spread 0.511° against a 0.5° limit. Two runs differed by about 3 cm and 2.9°, with no cause found. A serial swap inverts the result | `SELF-REPORTED` (logbook) |
| OpenCV in the project `.venv` | 5.0.0: the hand-eye **constants exist, but `calibrateHandEye` and `calibrateRobotWorldHandEye` are missing** from the Python bindings | `CONFIRMED` |
| OpenCV 4.13 (`~/projects/ml_project`) | Has both functions | `CONFIRMED` |
| Hardware access | No cameras connected to this machine. Robot and cameras are on the lab PC | `CONFIRMED` |

## 2. Research and alternatives

**Questions:**
1. Which solver to use?
2. How should the poses be chosen?
3. Is a markerless method worth it?
4. How should the result be moved into Genesis?

**Sources (accessed 2026-12-15):**

| Source | Type | Used for | Limits |
|---|---|---|---|
| Ali et al., "Methods for Simultaneous Robot-World-Hand–Eye Calibration: A Comparative Study", *Sensors* 2019 ([PMC6631330](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6631330/)) | Peer-reviewed comparison | Separate (AX = XB) vs simultaneous (AX = ZB) methods; reprojection-based refinement helps | Only the abstract was read; tables not checked |
| PLOS ONE 2022 evaluation of six hand-eye algorithms ([PMC9581431](https://pmc.ncbi.nlm.nih.gov/articles/PMC9581431)) | Peer-reviewed | A wider rotation span helps the separate methods but can hurt the simultaneous ones. Rotation and translation noise act differently | Summary only |
| OpenCV `calib3d` docs ([4.5.5](https://docs.opencv.org/4.5.5/d9/d0c/group__calib3d.html)) | Official documentation | `calibrateHandEye` (Tsai, Park, Horaud, Andreff, Daniilidis) and `calibrateRobotWorldHandEye` (Shah, Li); frame conventions | Version 4.x; not available in our 5.0 build |
| Franka docs, "Robot and interface specifications" ([frankaemika.github.io](https://frankaemika.github.io/docs/control_parameters.html)) | Official documentation | DH table, flange d = 0.107 m | Confirmed numerically today against the recorder |
| EasyHeC, arXiv [2305.01191](https://arxiv.org/pdf/2305.01191) | Preprint | Markerless alternative (differentiable rendering of the robot mask) | Reported results, not reproduced |
| Pose-selection studies, arXiv [1311.6658](https://arxiv.org/pdf/1311.6658), [1709.00846](https://arxiv.org/pdf/1709.00846) | Preprints | More poses and more angular diversity lower the error | Different setups |
| Tsai & Lenz 1989; Park & Martin 1994; Daniilidis 1999 | Classic papers | The closed-form solvers behind OpenCV | Not re-read for this plan |

**Alternatives**

| Option | For | Against | Verdict |
|---|---|---|---|
| **A. ChArUco + robot joint angles, closed-form solvers, then reprojection refinement** | Standard and well understood; the board and detection code already exist; flange pose from joint angles is confirmed exact | Needs a rigid board mount for O9; needs about 20 stations per camera | **Recommended** |
| B. Same as A, but the head camera is solved by chaining through the wrist camera (board fixed on the table) | No board mount on the robot | Errors add up through two calibrations; O9 would depend on O10 | Used only as a **cross-check** (W5) |
| C. Markerless, robot-mask rendering (EasyHeC-style) | No target; can be repeated any time | GPU and rendering setup; a new method to validate; less established | Fallback for re-checks if the camera moves |
| D. Measure by hand (tape, CAD) | Fast | cm-level error; no validation | Rejected, except as a rough sanity check |
| E. No calibration (place the Genesis camera by eye) | Free | Superquadrics not in the robot frame; sim and real views drift apart | Rejected |

## 3. Work items

| Work ID | Outcome and scope | Priority, rationale | Owner role | Depends on | Acceptance criteria |
|---|---|---|---|---|---|
| **W9.0** | Setup fixes in the recorder: correct the serial-to-role mapping (F11); remove the lateral camera; store invalid depth as 0 (F13); note the wrist camera model | 5: a swap inverts the result (October lesson) | **Owner** (the recorder is not in this repo) | none | A test capture shows `head` = …086 (fixed view) and `wrist` = …805 (moving view), checked by image |
| **W9.1** | Offline toolkit in `calibration/` (CPU, no hardware): board detection (adapted from the October utilities), flange pose from joint angles (DH, confirmed), solvers, refinement, reports | 5: everything else uses it | This session | D-C3, D-C6 | Synthetic tests: known `T_base_head` and `T_flange_wrist` recovered within 1 mm and 0.1° with noise-free data, and within 3 mm and 0.3° with 0.3 px corner noise and 0.1 mm robot noise; a frame-convention test catches a swapped or inverted input (the classic bug) |
| **W9.2** | Capture tool for the lab PC: at each station, the robot is still; save the colour image (lossless PNG), the aligned depth, the joint angles and the camera serial; a live overlay shows the board detection | 5 | This session (code); owner runs it | W9.0, D-C1 | A dry run on the lab PC saves 3 stations with matching serials and joint angles |
| **W9.3** | **O9 capture and solve.** Board rigidly fixed to the flange or hand. 20–25 stations seen by the head camera, plus 5 held out. Rotation spread ≥ 30° about at least 2 axes; board at 0.5–1.2 m | 5 | Owner (robot), this session (solve) | W9.1, W9.2, D-C2 | See §5 |
| **W9.4** | **O10 capture and solve.** Board fixed to the table. 20–25 stations of the wrist camera, plus 5 held out. Same rotation spread; board within the wrist camera's depth range | 4 | Owner (robot), this session (solve) | W9.1, W9.2 | See §5 |
| **W9.5** | **Validation:** held-out errors; agreement between solvers; cross-check through the static table board (option B); depth-plane check; a second session on another day for repeatability; optional touch test | 5: October showed that one run is not enough | Independent validator; owner for the robot | W9.3, W9.4 | §5 met in both sessions |
| **W9.6** | **Genesis export:** a calibration file in OpenCV convention → head camera placed with `set_pose`, wrist camera with `attach(link7, T_link7_flange · T_flange_wrist)`, converted to the OpenGL axes; FOV from fy at the policy resolution. **Overlay test:** render the robot at recorded joint angles and compare it with the real image | 5: this is the reason for O9/O10 | This session | W9.5, D-C5 | Robot silhouette edges within ≤ 5 px of the real image at 640×480 (median) for both cameras; a unit test of the axis conversion |
| **W9.7** | Independent review and thesis evidence | 4 | Critic / validator; owner | W9.6 | Review report; evidence copied to `docs/thesis_evidence/` after acceptance (evidence policy) |

## 4. Method details

**Robot pose.** Use the flange pose `T_base_flange` from the recorded joint angles with the Franka DH table. This was confirmed exact against the recorder today. It does not depend on the TCP or end-effector setting of the controller. Limit: it is the nominal kinematics. The real arm's absolute error, likely a few mm, cannot be removed by this plan.

**O9 (eye-to-hand).**
- Unknowns: `T_base_head` and `T_flange_board`.
- Equation: `T_head_board(i) = inv(T_base_head) · T_base_flange(i) · T_flange_board`.
- Initial guess: `calibrateRobotWorldHandEye` (Shah and Li), and `calibrateHandEye` with inverted robot poses (Tsai, Park, Daniilidis).
- Final step: a joint least-squares refinement of the **corner reprojection error** over all stations.

**O10 (eye-in-hand).**
- Unknowns: `T_flange_wrist` and `T_base_board`.
- Equation: `T_wrist_board(i) = inv(T_base_flange(i) · T_flange_wrist) · T_base_board`.
- Same solvers and refinement.

**Station capture.**
- The robot must be still (joint speed close to 0) for at least 0.5 s before the frame is saved. The cameras have no hardware sync and the robot runs at 20 Hz, so stillness removes timing error.
- Drop stations where:
  - fewer than 20 corners are found;
  - the reprojection RMS is above 1 px;
  - the pose is ambiguous;
  - the board is seen at more than 60° (all of these are October rules).

**Cross-check (option B).** During the O10 capture the head camera also sees the static table board. This gives `T_base_board` in two ways: `T_base_head · T_head_board`, and directly from O10. Their difference measures the combined error without extra equipment.

**Genesis.**
- Genesis places the principal point at the centre. The head camera's is off by (+7.4, −4.3) px at 1920×1080, which is about (+2.5, −1.4) px at 640×360.
- Options: accept it, or render larger and crop with the offset (D-C5). Check `fx ≈ fy` (0.05 % apart: acceptable).
- Conversion: OpenCV optical frame → Genesis camera frame = flip y and z. A unit test fixes this so it cannot be silently mirrored.

## 5. Acceptance criteria (proposed; D-C4)

| Check | O9 head | O10 wrist |
|---|---|---|
| Held-out corner reprojection RMS (1920×1080) | ≤ 1.5 px | ≤ 1.5 px |
| Held-out corner position error in metres (median / 95th percentile) | ≤ 3 / 6 mm | ≤ 2 / 4 mm |
| Spread between solvers before refinement | ≤ 5 mm, ≤ 0.5° | ≤ 3 mm, ≤ 0.5° |
| ↳ *v1.2: report only, not a gate (C-2, approved by the owner 2026-12-16)* | | |
| Repeatability: session 1 vs session 2 | ≤ 5 mm, ≤ 0.5° | ≤ 3 mm, ≤ 0.5° |
| Cross-check through the table board (option B) | ≤ 8 mm, ≤ 1° (combined) | — |
| Depth plane vs PnP board distance | ≤ 1 % of the distance | ≤ 1 % |
| Genesis overlay (W9.6) | ≤ 5 px median edge distance at 640×480 | same |

**Stop rule:** if session 2 misses repeatability, stop and find the cause before going further. In October, two runs differed by 3 cm and the cause was never found.

## 6. Dependency graph

```text
W9.0 (owner) -> W9.2
D-C1, D-C3, D-C6 -> W9.1
W9.1 -> W9.2
W9.1, W9.2, D-C2 -> W9.3
W9.1, W9.2 -> W9.4
W9.3, W9.4 -> W9.5
W9.5, D-C5 -> W9.6
W9.6 -> W9.7
```

- No cycles. O9 does not depend on O10; option B is used only as a check.
- **Critical path:** W9.0 → lab session 1 (W9.3 and W9.4 in one visit) → session 2 → W9.6.
- **External:** lab PC access and the operator for the robot (owner).

## 7. Waves and gates

| Wave | Items | Budget (estimate) | Entry gate | Exit gate | Stop / escalate |
|---|---|---|---|---|---|
| 0 | W9.0 (owner) ∥ W9.1 (here) | W9.1: 1–2 sessions of work, CPU only, no downloads except OpenCV 4.x into a separate env (about 100 MB) | Plan approved; D-C3, D-C6 decided | W9.1 synthetic tests pass; W9.0 test capture checked | Synthetic recovery misses its limits |
| 1 | W9.2 dry run, then lab session 1: W9.3 + W9.4 | About 3 h in the lab | Wave 0 done; D-C1, D-C2 decided | Data saved; first solve meets §5 except repeatability | Any serial mismatch; board slips on the mount (residuals grow over time) |
| 2 | Lab session 2 (another day), W9.5 | About 2 h in the lab | Wave 1 passed | All §5 checks pass | Repeatability missed → stop and find the cause |
| 3 | W9.6, W9.7 | 1 session; GPU for rendering (local) | Wave 2 passed | Overlay within limits; review accepted | Overlay off by > 5 px → recheck conventions before re-calibrating |

- **Robot motion:** all robot motion is done by the owner by teleop or hand-guiding. This plan writes no code that commands the robot. The optional touch test (W9.5) needs its own explicit approval.
- **Recalibrate** whenever a camera or its mount is moved or bumped, and log it (the recorder should store the calibration file ID in each episode).

## 8. Risks

| Risk | Impact | Mitigation or test | Trigger and contingency |
|---|---|---|---|
| Camera labels still swapped | Result inverted or for the wrong camera | W9.0; the capture tool checks serials | Mismatch → stop the capture |
| Board slips in the gripper (O9) | Biased `T_base_head` | Rigid mount (D-C2); residuals checked over time; final stations repeat the first ones | Residual trend → remount and redo |
| Too little rotation (eye-to-hand, the board must stay in view) | Poorly fixed rotation | Plan stations with tilts of ±30–40°; check the rotation spread live | Spread < 30° → add stations |
| Wrist camera too close for depth (if it is a D435, minimum about 0.3 m) | Depth check fails; RGB is still fine | Stations at 0.3–0.6 m; depth check only where valid | Note it; RGB result still stands |
| Factory intrinsics are off (distortion stored as 0) | Bias in the pose | Check reprojection on all stations | RMS > 1 px → calibrate intrinsics from the same images (D-C5) |
| Nominal kinematics error of the arm | mm-level floor | Report it as a limit; repeatability and cross-check bound it | — |
| H.264 frames used instead of stills | Lower corner accuracy | Capture lossless PNG stills | — |
| Genesis axis convention or centred principal point | Mirrored or shifted sim camera | Unit test; overlay test; crop option | Overlay fail → fix before recalibrating |
| Mixing OpenCV 4 and 5 | Breaks the tested pipeline | Keep OpenCV 4 in a separate env; never change the main `.venv` | — |

## 9. Decisions for the owner

| ID | Decision | Options | Recommendation |
|---|---|---|---|
| D-C1 | How to read joint angles and move the robot during capture | (a) teleop or hand-guiding to each station, with the capture tool reading joint angles from the recorder's robot interface; (b) record a slow "calibration episode" with the existing recorder and pick still frames offline; (c) scripted poses | **(a)**; (b) as a fallback. What interface does the recorder use to read the robot state? |
| D-C2 | Board mount for O9 | (a) a printed or clamped plate on the hand; (b) the board held in the gripper fingers | **(a)**. (b) only with a check for slip |
| D-C3 | OpenCV hand-eye functions | (a) separate small env with OpenCV 4.13 for the solve step; (b) write the solvers ourselves; (c) downgrade the main `.venv` | **(a)**: no risk to the 236 tested pipeline. (c) rejected |
| D-C4 | Acceptance limits | §5 values, or your own | Approve §5 |
| D-C5 | Intrinsics and Genesis resolution | Factory intrinsics checked by reprojection; which image size the policy sees (640×480 protocol, 1920×1080 recordings, 518×518 policy input); accept the principal-point offset or crop | Factory intrinsics; Genesis at the policy's real input size; crop if the offset is > 2 px at that size |
| D-C6 | Where the code lives | (a) `calibration/` tracked in git on a new branch, raw captures git-ignored; (b) untracked | **(a)**. Evidence goes to `docs/thesis_evidence/` after acceptance |
| D-C7 | Optional touch test (robot moves the TCP slowly to a board corner predicted by the head camera) | Do it, or skip it | Decide after session 2. It needs explicit approval because it moves the robot |
| D-C8 | Wrist camera model (D405, D435 or D435i?) | — | Fact needed for the depth range and the station distances |

**Requested approval:** this plan as written, with Wave 0 to start: W9.1 here (offline, CPU), plus W9.0 on your side.

## 10. Change note v1.1 (2026-12-15, after Wave 0 started)

**Owner answers**

| Decision | Answer | Effect on the plan |
|---|---|---|
| D-C8 | The wrist camera is a **D435** | Its depth starts at roughly 0.3 m (Intel datasheet value, not checked here). O10 stations stay at 0.3–0.6 m; the depth check uses only corners with valid depth |
| D-C2 | A **smaller printed board**, taped with double-sided tape **directly on the flange, with the gripper removed** | See C-1 |
| D-C1 | The recorder probably reads the robot with libfranka; the owner will check | W9.2 (capture tool) waits for this |
| D-C3, D-C6 | Approved as recommended, with the plan. All work of this session lives in `scripts/calibration/` (owner's choice) | Separate env in `scripts/calibration/.venv`. Nothing is committed yet |

**C-1. Board on the flange, gripper removed: what to watch** (owner decides and acts on the robot)
1. **End-effector settings.** With the gripper off, set the end effector in Franka Desk to match (no gripper, plus the plate's mass). If Desk still expects the Franka Hand, the robot's load model is wrong. Hand-guiding can then drift, and the robot may stop with reflex errors. *Not checked here; please confirm in Desk.*
2. **Wrist camera mount.** If the wrist camera is mounted on the gripper, it comes off with it. O10 must then be done after the gripper is back, and the camera must not be moved between O10 and recording. If the mount sits between the flange and the hand, check that the board plate doesn't hit it. *Where is the wrist camera mounted?*
3. **Flat and rigid.** Glue the print on a flat rigid plate (acrylic, aluminium or foam board) and tape the plate to the flange. Any part of the paper that lifts bends the board.
4. **Tape creep.** The fit treats the board as fixed to the flange. Checks:
   - the solve reports the residual drift (last third against first third);
   - repeat the first station at the end of the session;
   - take the session in one go, without long pauses.
5. **Board size.** The flange board is now **6 × 4 squares of 30 mm (180 × 120 mm plus a 5 mm margin)**, not the 7 × 5 board of 22 mm first planned. In rendered views with blur and noise (below), 22 mm squares are found in only 58 % of views at 1.0 m and 40° tilt, and in none at 1.2 m. The head camera sees the table at about 0.95 m. If 180 × 120 mm is too large, a 5 × 4 board of 30 mm squares (150 × 120 mm) works to 1.2 m at up to 40° tilt.
6. **Tilt the board toward the camera at every station (20–45°).** A flat board seen straight on has two possible poses, so the detector rejects those views (the October rule).

**C-2. Proposed change to an acceptance criterion (needs your approval).** Make "spread between solvers before refinement" a reported number, not a gate. On synthetic eye-to-hand data with realistic noise, the closed-form methods are 1.6–6 mm off (median over 20 seeds; p90 up to 13 mm). The refined result is 0.28 mm off. So this gate would fail on good data and says little about the final result. The held-out, repeatability, cross-check and depth gates stay.

**C-3. Budget.** The separate env takes 415 MB on disk, not the 100 MB estimated (numpy, scipy and h5py are included).

**W9.1 result (offline toolkit, `scripts/calibration/`)**

| Check | Result | Label |
|---|---|---|
| Test suite (`tests/`) | **39 passed**, 45 s, CPU | `CONFIRMED` |
| Noise-free synthetic: every OpenCV method (Tsai, Park, Horaud, Andreff, Daniilidis, Shah, Li) and the refinement, both setups | camera within 1 mm and 0.1°; refinement within 1 µm | `CONFIRMED` |
| Noisy synthetic (0.3 px, 0.1 mm, 0.01°), 3 seeds per setup | within 3 mm and 0.3° (plan limit) | `CONFIRMED` |
| End to end: rendered 1920×1080 images + joint angles (by IK) → `solve_stations.py` → `calibration.yaml` | head within 1.5 mm and 0.15°; wrist the same | `CONFIRMED` |
| Wrong input is caught: inverted robot poses, the wrong setup, stations shifted by one | fit RMS > 5 px (a fit on good data gives < 1 px) | `CONFIRMED` |
| Camera serial mismatch; wrong image size | the solve stops (exit code 2) | `CONFIRMED` |
| Kinematics: q = 0 pose; recorder's TCP poses; the Genesis MJCF flange | exact (< 1 µm) | `CONFIRMED` |
| Printable board: the SVG reproduces the board image pixel for pixel, at exact size | yes | `CONFIRMED` |
| Mutation check: 6 planted bugs (TCP yaw sign, flange offset, two frame inversions, eye-in-hand term, serial check removed) | 6/6 caught | `CONFIRMED` |
| Predicted accuracy, 25 stations (synthetic, plausible geometry, **optimistic**: no real kinematic error) | head: 0.30 mm, 0.02° (median); wrist: 0.22 mm, 0.04° | `SUPPORTED` |

**Next:** W9.0 (owner: recorder fixes, removing the lateral camera), D-C1 (robot interface), then W9.2 (capture tool) and the C-1 questions.

## 11. Change note v1.2 (2026-12-16)

**Owner answers:** C-2 is approved (solver spread is reported only). The wrist camera sits on a **3D-printed support clamped between the flange and the hand**. Commit the work on a new branch.

**C-4. Order of work, because of the wrist camera support.** The hand's bolts also clamp the support (*confirmed by the owner, 2026-12-16*). So removing the hand for O9 frees the support, and the wrist camera can move on the flange. A printed part has no dowel pins, so its rotation about the flange axis may not return to the same place.
1. Do **O9 first** (gripper off, board on the flange or on the support's face).
2. Re-mount the hand and the support, tighten, and **do not take them apart again**.
3. Then do **O10**. Any later removal of the hand invalidates `T_flange_wrist`: recalibrate, and log it.
4. During O9, check that the board plate clears the camera support. The plate can sit on the support's face if it is flat and rigid; the fit doesn't care where the board is, as long as it doesn't move.

**C-5. Station plans.** `plan_stations.py` writes the recommended stations for W9.2–W9.4 to `stations/` (JSON) and `STATION_PLAN.html` (figures). They are computed for an **assumed** head-camera pose and wrist-camera mount, because those are the unknowns. Each station is described relative to the camera (distance, tilt, where the board sits in the image), so the operator matches the camera view, not the drawn arm.

## 12. Change note v1.3 (2026-12-16, after the recorder analysis)

**Source.** An agent with the recorder code answered this session's recorder-analysis prompt (kept outside the repo). The recorder is confidential: this note keeps only the facts the plan needs, with no file names or code. Those facts are `SELF-REPORTED` (from code this session cannot read) unless marked otherwise.

**Facts that change the plan**

| # | Fact | Effect |
|---|---|---|
| R1 | The robot runs on ROS 1 `franka_ros` 0.10.1 and `libfranka` 0.9.0. `franka_control` holds the only robot connection; it publishes the **measured** `q` and `dq` at 200 Hz | D-C1 answered. A capture tool reads `q` from a ROS topic; it never connects to the robot |
| R2 | The recorder's `ee_pos`/`ee_ori` come from its own kinematics on measured `q` (flange + 0.1034 m, yaw −45°) | Matches the toolkit's kinematics, which reproduced these values exactly (`CONFIRMED`, W9.1) |
| R3 | Teleop commands translation plus roll and pitch; yaw is always 0; joint 7 is a separate command | All three orientation axes can be reached (roll, pitch, then joint 7), but slowly. Explains the zero rotation columns (audit F4) |
| R4 | Teleop limits: workspace box x 0.15–0.80, y −0.65–0.65, z 0.05–0.90 m; joint margin 5° | **All 62 planned stations are inside the box, and all keep more than 5° from the joint limits** (`CONFIRMED`, checked here on `stations/*.json`) |
| R5 | Hand-guiding is not a teleop mode: teleop stops sending commands, but the robot state is still published | Hand-guiding works for capture, because the tool needs only `q` at rest |
| R6 | The robot launch file loads the Franka Hand, and the recorder won't start an episode without a live gripper stream. The code doesn't set the end-effector load; Desk does | O9 (hand off) can't use the recorder. The launch must start without the gripper, and Desk must have the right end effector (C-1 item 1) |
| R7 | The recorder owns both RealSense cameras while it runs. A second process can't open them | The capture tool and the recorder can't run at the same time |
| R8 | Intrinsics and distortion are read from each camera at start-up. Zero distortion is what the D435 colour sensor returns | No change: the plan already checks reprojection (risk row "factory intrinsics", D-C5) |
| R9 | Current recorder config maps the serials correctly; the swapped episode came from an older config (inferred) | W9.0 becomes: check the mapping by image. The capture tool checks serials anyway |
| R10 | Extrinsics are stored as `{parent, T}`, a row-major 4×4 transform, parent → camera optical frame | W9.6 writes this format as well. The direction of `T` needs the owner's check (question 3 below) |
| R11 | There is no still or snapshot feature. Colour is stored as H.264 | Option (b) of D-C1 (offline extraction from episodes) would use lossy images and 20 Hz robot data. Kept as the last fallback only |
| R12 | Lab PC: Ubuntu 20.04 with ROS Noetic, Python 3.8, OpenCV 4.10, `pyrealsense2` 2.55. Files leave the lab PC by `scp` | The capture tool must run on Python 3.8 with these system packages, and install nothing. The solve stays on this machine (its env needs Python ≥ 3.10) |

**C-6. Capture tool design (W9.2), recommended.** A standalone script on the lab PC; the recorder doesn't run during calibration.
1. Start `franka_control` without the gripper (O9) or with it (O10); no teleop controller is needed for hand-guiding.
2. The tool subscribes to the standard `franka_ros` state topic (`franka_msgs/FrankaState`) and opens the one camera it needs with `pyrealsense2`, by serial.
3. At each station, the owner presses a key. The tool waits until every |`dq`| < 0.005 rad/s for 0.5 s, then saves the colour image as PNG, the raw depth (16-bit PNG, 0 = invalid), the camera intrinsics and depth-to-colour extrinsics, the median `q` over that window, and the robot's own flange pose (`O_T_EE · inv(F_T_EE)`) as a cross-check on the kinematics.
4. A live window shows the board detection and the station target from `stations/*.json`.
5. Output is the session format `solve_stations.py` already reads (`session.yaml` + `stations.jsonl`).

Why not the alternatives:
- (a) a calibration mode inside the recorder needs changes to confidential code, which this session can't write or test;
- (b) offline extraction from episodes gives lossy images and fails for O9, where the recorder won't start without the hand.

**Questions for the owner (before W9.2)**
1. Will you hand-guide to the stations or use teleop? Hand-guiding is faster for the tilted views. Check in the lab that pressing the guiding button with no controller running doesn't stop the robot with an error.
2. Can the launch file start without the gripper (in `franka_control`, the `load_gripper` argument)? And which end-effector profile will Desk use with the hand off?
3. Does the recorder's `T` mean the camera pose in the parent frame (`T_parent_camera`)? The toolkit stores `T_base_cam` and `T_flange_cam` that way.
4. Was the 65 m depth seen in the HDF5 itself, or only after decoding the depth video? The agent finds no path in the current code that writes it (audit F13).

**Owner answers (2026-12-16, later):**
1. Hand-guiding, not teleop.
2. The teleop launch can't run without the gripper. Desk end effector: **None** with the hand off.
3. `T` is the camera pose in the parent frame, as the toolkit stores it.
4. The 65 m depth is in the HDF5 itself.

**C-7. Effects of these answers**
1. **Robot driver for capture.** Use the plain `franka_ros` launch, not the teleop one: `roslaunch franka_control franka_control.launch robot_ip:=<IP> load_gripper:=false`. In `franka_ros` 0.10.1 this starts only the driver and the state controller, and with no motion controller the driver keeps reading the robot state (`CONFIRMED` from the public source). It sends no commands.
2. **Desk "None" leaves the board's mass out.** The Franka manual (10.21, "Start-up", p. 127) says to set the correct mass before guiding: with too little mass set, the arm sinks when the guiding button is pressed. The plate, print and tape weigh roughly 0.1 kg (estimate: 3 mm acrylic, 180 × 120 mm). **Recommended:** weigh the plate and use Desk's "User defined" end effector with that mass. Its centre sits about 2 mm from the flange, on its axis. Keep "None" only if the plate weighs a few grams. The calibration result doesn't depend on this; the robot's flange pose is `O_T_EE · inv(F_T_EE)` for any setting. Set Desk back to the hand profile before O10 and before teleop.
3. **Correction to C-4, item 4.** With the hand off, the camera support is loose (the hand's bolts clamp it), so the board can't sit on the support's face. Take the support off for O9 and tape the plate to the bare flange.
4. **65 m depth (audit F13).** In the episode's wrist depth (the `agentview` key), most values above 60 m sit between 65,391 and 65,402 mm. Read as signed 16-bit numbers, these are −134 to −145 mm, so a negative depth was wrapped into `uint16`. Another 54,555 pixels are exactly 65,535. This doesn't match the recorder agent's reading of the current code, so the episode was likely written by another build. It doesn't affect calibration, because the capture tool saves its own depth. Owner: rerun the recorder agent with these numbers.

**W9.2 status: code done; the dry run on the lab PC is next.**
- `capture_stations.py` (lab PC) uses `handeye/capture.py` (no ROS or RealSense in that module).
- A station is saved only if every joint stays below 0.005 rad/s and moves less than 0.2 mrad over 0.5 s, both before and after a camera frame newer than that window. The frame must also come from the expected camera serial.
- Each station also saves the robot's own flange pose. The solver compares it with the toolkit's kinematics (new gate `fk_matches_robot`: 1 mm, 0.1°). This catches wrong or stale joint data.

| Check | Result | Label |
|---|---|---|
| Calibration test suite | **67 passed** (21 new), CPU | `CONFIRMED` |
| Fake robot (30 Hz state) and fake camera (rendered images) → capture → `solve_stations.py`, both setups | camera within 2 mm and 0.2°; robot flange matches the toolkit within 1 µm | `CONFIRMED` |
| Refused: arm moving, let go only 0.2 s ago, bumped during the frame, wrong camera serial, slow creep, stream gap or stale stream | yes | `CONFIRMED` |
| Mutation check: 7 planted bugs (row-major state, missing gap, creep, after-frame and serial checks, holdout lost, flange not inverted) | 7/7 caught | `CONFIRMED` |
| Runs on the lab PC: Python 3.8 syntax; imports without scipy, rospy or pyrealsense2 | syntax and imports checked here; **not run on Python 3.8 or real hardware** | `SUPPORTED` |

**Lab PC OpenCV (owner, 2026-12-16):** the system Python has OpenCV **4.2.0**, not the 4.10 in R12. Version 4.2 has no ChArUco detector. The capture tool now falls back to a preview of the board's ArUco markers only; the board pose is checked later by the solver, which detects the board again with OpenCV 4.13. Tested here with a stand-in for the 4.2 calls (71 tests pass); not yet run on 4.2 itself (`SUPPORTED`).

**Next:** W9.2 dry run on the lab PC. Save 3 stations with the robot still and check that the serial and joint angles match. Also check that the state keeps arriving while you guide the arm. Guiding works with white lights; the tool only reads, so it should not need the blue execution mode (`UNVERIFIED`). Then W9.3 (O9).

