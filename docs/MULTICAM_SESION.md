# Multi-camera session: two-RealSense calibration and fusion (2026-10-23 → 2026-10-26)

> **Status: discarded (2026-11).** The project uses **one camera**. This document keeps the work for reference. The code is kept locally but is git-ignored and no longer registered as a console script (see [Code](#code)).

## Goal

A single view only sees one side of each object, so the cloud given to the shape network is partial (logbook, challenge A). The idea was to place a second D435 facing the first one across the table, fuse both instance clouds in one frame, and give SuperDec a more complete cloud.

## Why it was discarded

1. **SuperFlex handles partial clouds.** The `robust` SuperFlex checkpoint, now the recommended backend, was fine-tuned on partial clouds, so a single camera is enough. The second view was the workaround for a limit of SuperDec, which was trained on closed shapes.
2. **Calibration must be repeated whenever the rig moves.** Any bump of either camera breaks the extrinsic TF. Before every session, the board has to be placed at several stations (about 6) and the result has to be checked.
3. **The calibration was never fully reliable.** It was only accepted provisionally (rotation spread 0.511° vs. a 0.5° limit). Two runs differed by ~3 cm and ~2.9° with no explanation. The back camera reads depth ~1–1.6 % short.
4. **It was never tested on the real rig.** It was only validated offline on GraspNet, where the views are at most ~94° apart, while the real rig puts them ~180° apart.
5. **Extra cost and limits.** Fusion takes ~300 ms per frame pair, against 107 ms for single-view `fastsam_node`. The full pipeline reached only ~2.3 Hz. The cameras are not hardware-synchronised, so only static scenes work.
6. **More integration work.** Each camera would also need its own calibration to the robot base frame, and the second camera would need its own mount.

No measured comparison of SuperDec on single-view vs. fused clouds is recorded.

## Rig

| Camera | Serial | Frames / topics |
|---|---|---|
| `front` (reference) | `927522073086` | `front_link`, `front_color_optical_frame`, `/camera/front/...` |
| `back` | `819112071248` | `back_link`, `back_color_optical_frame`, `/camera/back/...` |

```bash
ros2 launch realsense2_camera rs_launch.py camera_namespace:=camera camera_name:=front serial_no:=_927522073086 \
  rgb_camera.color_profile:=1280,720,30 depth_module.depth_profile:=848,480,30 align_depth.enable:=true
# Same for back (camera_name:=back serial_no:=_819112071248).
```

## 1. Extrinsic calibration (`calibrate_extrinsics`)

Computes $T_{front\_link \leftarrow back\_link}$ from a ChArUco board seen by both cameras.

- **Board:** calib.io ChArUco, 11 × 8 squares, 24 mm squares, 18 mm markers, `DICT_4X4_50`, `legacy_pattern=true` (with the wrong layout no pose is found).
- **Stations:** place the board where both cameras see it and press Enter. The node takes 20 good frames per camera (IPPE + LM pose). It drops frames with few corners, an ambiguous pose, the board seen from behind, or RMS > 1 px. It also drops a station if the board moved.
- **Maths:** $T_{front \leftarrow back} = T_{front \leftarrow board}\,T_{back \leftarrow board}^{-1}$ per station, then the mean over stations (Markley quaternion averaging). Then it converts optical frames to link frames.
- **Checks:** camera serials (a swap would invert the TF), a held-out validation station (`v`), and the board depth from PnP compared with the depth image.
- **Output:** `calibration/front_back.yaml` (git-ignored) and a ready-to-run `static_transform_publisher` command. The node does not publish the TF.

```bash
ros2 run intel_realsense calibrate_extrinsics --ros-args -p square_m:=0.0240 -p marker_m:=0.0180
```

**Result in use (2026-10-26, second run):** 5 stations (centre, left, right, raised, tilted) + 1 validation station, board 0.4–0.6 m from each camera. `t = (0.581, −0.011, 0.580)` m.

| Check | Value | Limit | |
|---|---|---|---|
| Validation-station corner residual | 2.94 mm | 5 mm | ✅ |
| Station spread (translation / rotation) | 3.49 mm / 0.511° | 5 mm / 0.5° | ✅ / ❌ marginal |
| Max reprojection RMS | 0.86 px | 1 px | ✅ |
| Depth vs. PnP, front / back | 0.34 % / 0.99 % | 1.5 % | ✅ |

**Open issues when discarded:**

- **Run-to-run discrepancy:** the first run gave `t = (0.550, −0.011, 0.578)` m, ~3 cm and ~2.9° from the second. This is far beyond the reported spreads.
- **Back depth bias:** back reads ~1–1.6 % short (~5 mm at 0.5 m). Likely fix: Tare / on-chip calibration (firmware 5.11.1.100 is old).
- **Tests:** 20 synthetic tests in `test/test_calibration.py`. The synthetic board must be rendered with ×4 supersampling; without it, aliasing adds ~8 mm of error to the TF.

## 2. Both views in RViz

Run the `static_transform_publisher` command, set *Fixed Frame* = `front_link` in RViz and add both clouds. To see segmented objects, add the debug topics `/fastsam_front/front/points` and `/fastsam_front/back/points` of the fusion node (both already in front's frame).

## 3. Fusion node (`fastsam_fusion_node`)

One node reads both cameras and publishes one fused instance cloud in front's optical frame, on the topics `superdec_node` already reads.

**Design decisions (user):**

- One node and **one FastSAM model**: both images go through one batched forward pass.
- No copied logic: shared code lives in `fastsam_utils.py` / `bgrem_utils.py`. `fastsam_node` was refactored to use the same functions, and its output stayed bit-identical. **This refactor is still in use.**
- If one camera fails, nothing is published (no silent single-view fallback).

**How it works:**

1. Synchronise colour + aligned depth of both cameras (`sync_slop` 0.05 s).
2. Per view: flying-pixel rejection, own RANSAC table plane, raised-pixel mask.
3. FastSAM on both images in one batch; table filter and optional CLIP prompt per view.
4. Look up $T_{front \leftarrow back}$ from tf2 and move back's points into front's frame. Drop back points that are not above **front's** table plane.
5. **Match instances** by mutual silhouette votes: project each view's cloud into the other image and count how many points land on each silhouette. Accept a pair if the score is ≥ `match_min_votes` (0.5) and the clouds are ≤ `match_max_gap` (0.03 m) apart.
6. Matched back instances take the front id; unmatched ones get new ids (`keep_unmatched`).
7. Log the agreement between both table planes (deg / mm) as a live check of the calibration.

```bash
ros2 launch intel_realsense sq_launch.py fusion:=true   # fastsam_fusion_node (as fastsam_front) + superdec_node
```

Outputs: `/fastsam_front/foreground/points` (fused `x, y, z, instance`, front's optical frame) and `/fastsam_front/foreground/plane` (front's plane, latched); debug `~/front|back/points` and `~/front|back/mask`. `prompt_cli` works unchanged.

**Validation (offline only).** GraspNet-1Billion scenes 0000–0004, RealSense, 4 view pairs, ground-truth camera poses used as the TF.

| Check | Result |
|---|---|
| Matching, segment everything | 262 matches: 235 GT-consistent (89.7 %), 1 wrong, 31 missed |
| Matching, prompt `bottle, box, can, banana` | 29 matches, 28 correct; many back-only instances (CLIP picks masks independently per view) |
| Plane agreement front vs. back | median 1.08° / 2.9 mm, max 2.04° / 6.5 mm |
| Cost per pair (RTX 4080 Laptop) | ~300 ms (p95 ~370 ms), 665 MiB VRAM |
| ROS replay with SuperDec on the same GPU | ~2.3 Hz, ~10 MB clouds |
| Unit tests (fusion, calibration, `bgrem_utils`, merge) | 60 passed |

With `match_min_votes` = 0.3: 251 consistent, 1 wrong, 13 missed (candidate for the real rig, never tuned there).

**Limitations:** not tested on the real rig; no hardware sync (static scenes only); ~2–3 Hz; no ICP refinement of the TF.

## Code

Kept locally, git-ignored, and not registered in `setup.py` (so `ros2 run` cannot find them after a rebuild):

| File | Content |
|---|---|
| `intel_realsense/calibrate_extrinsics.py`, `calibration_utils.py` | Calibration node and ROS-free maths |
| `intel_realsense/fastsam_fusion.py`, `fusion_utils.py` | Fusion node and ROS-free matching/fusion |
| `test/test_calibration.py`, `test/test_fusion.py` | 20 calibration tests, fusion tests |

Still in the repository: the shared helpers in `fastsam_utils.py` / `bgrem_utils.py` (used by `fastsam_node`) and the `fusion` argument of `sq_launch.py`.
