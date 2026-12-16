# Franka Teleop Software Analysis

## Summary

The calibration tool should run **inside the recorder process**, where the selected RealSense streams and latest measured joint state already coexist. On a trigger, it should wait for low `dq`, copy the latest colour/depth frame, save lossless PNGs plus `q` and serial metadata, then append `stations.jsonl`. A separate process does **not** need another libfranka connection because `/ds3_teleop/robot_state` and the full FrankaState are already published, but it cannot reliably open the same RealSense cameras while the recorder owns them.

## A. Robot State

- **A1 — CONFIRMED:** The real backend is ROS 1 `franka_ros` 0.10.1 with `libfranka` 0.9.0. The `franka_control`/`franka_hw` process owns the FCI connection; neither recorder nor teleop core connects directly. `README.md:17`, `real.launch:18`.
- **A2 — CONFIRMED:** Compact state uses measured `FrankaState.q` and `dq` at the configured 200 Hz state-controller rate, not desired `q_d`. It also carries measured external torque and base-frame external wrench. `ds3_ros1_adapter.py:110`, `real.launch:28`.
- **A2 pose — CONFIRMED:** LIBERO `ee_pos` and `ee_ori` use the recorder’s own forward kinematics from measured `q`, not robot `O_T_EE`. The TCP is flange plus `z=0.1034 m` and `yaw=-45°`. Full Franka `O_T_EE`, `F_T_EE`, `NE_T_EE` and `EE_T_K` remain available in the raw state stream. `recorder.py:590`, `kinematics.py:55`, `ds3_ros1_adapter.py:37`.
- **A3 — CONFIRMED:** A second process may subscribe to `/ds3_teleop/robot_state` or `/ds3_teleop/franka_state_full`; it need not connect to the robot. The raw full state is bridged ROS 1→ROS 2 at its native rate. `ros1_bridge.yaml:15`, `recorder_node.py:217`.
- **A4 — CONFIRMED:** Alignment uses host `time.monotonic()` receive times for robot and camera frames. Camera device timestamps are retained separately but not converted into a common clock. Each sample takes the latest state and latest frame independently, with no interpolation. `raw_robot.py:5`, `recorder.py:590`, `sync.py:1`. Typical state latency should be a few milliseconds; camera age may be approximately one 30 Hz period. Limits are 100 ms robot age and 100 ms frame age.

## B. Poses

- **B1 — CONFIRMED:** PS4 teleop supports translation and roll/pitch. Cartesian yaw is explicitly forced to zero; joint 7 is a separate joint-space command. It can tilt the flange in varied directions, but cannot directly command full three-axis orientation. `input_mapping.py:36`, `resolved_rate.py:36`.
- **B2 — CONFIRMED:** Guiding mode is not implemented as a teleop controller. If the robot enters guiding mode, the core sees a non-`move` mode and disables command output. The recorder can still receive state passively, but a normal demonstration cannot start under the usual readiness checks. `core.py:263`.
- **B3 — CONFIRMED:** Limits include 0.10 m/s linear, 0.30 rad/s angular, 0.50 rad/s joint 7, 0.75 m/s² linear acceleration, 2.0 rad/s² angular acceleration, 5° joint margins, and a workspace box `[0.15,-0.65,0.05]` to `[0.80,0.65,0.90]` m. Real-robot velocity scale is 0.25. `teleop_params.yaml:16`, `teleop_params.yaml:30`.

## C. Gripper Removal

- **C1 — CONFIRMED:** The real launch requests the Franka Hand, and the recorder refuses a stale stream after 0.5 s. Without the Hand, driver startup may fail or the recorder will not start an episode; it is not gripper-optional. `real.launch:18`, `recorder.py:267`.
- **C2 — CONFIRMED:** The code does not set end-effector mass, centre of mass, inertia, `NE_T_EE`, or `EE_T_K`. These are expected to be configured in Franka Desk. `teleop_node.py:29`, `real.launch.py:14`.

## D. Cameras

- **D1 — CONFIRMED:** Roles come from the YAML keys and each key’s serial. The current file maps the supplied head serial to `agentview` and wrist serial to `eye_in_hand`. `recorder.yaml:3`.
- **D1 cause — INFERRED:** The recorded swap was therefore from an earlier/deployed serial assignment or misidentification, not camera enumeration order. The fix belongs in recorder configuration, followed by visual serial verification.
- **D2 — CONFIRMED:** Remove `sideview` from the camera mapping. `agentview` and `eye_in_hand` are required; `sideview` is optional. `recorder.py:29`, `recorder.py:53`.
- **D3 — CONFIRMED:** Intrinsics and distortion are queried from RealSense at stream start. Zero colour distortion means the device returned zeros; it is not hard-coded for real cameras. `cameras.py:333`, `cameras.py:408`.
- **D4 — CONFIRMED:** Full-resolution depth remains unaligned. The 128×128 depth is reprojected in the sampler using RealSense depth-to-colour intrinsics/extrinsics. `images.py:55`, `recorder.py:609`.
- **D4 / 65.4 m — INFERRED:** Current code does **not** support the negative-wrap hypothesis: it rejects non-positive projected depth through `NaN`, clips valid results to 1–65535, then converts to uint16. The episode’s values came from another binary/configuration, device data, or a downstream decode; the corresponding raw depth frame and registered frame are needed to distinguish those. `images.py:110`.
- **D5 — CONFIRMED:** Camera-to-robot extrinsics are optional YAML metadata, currently absent and therefore serialized as `null`. The documented format is `{parent, T}`, with a row-major 4×4 transform to the camera optical frame. It is not used by the depth registration path; no ChArUco calibration implementation exists. `recorder.yaml:10`, `cameras.py:524`.

## E. Calibration Stills

- **E1 — CONFIRMED:** No on-demand still, snapshot, pause-and-capture, or mark feature exists. Colour full-resolution recording is H.264; depth is lossless FFV1 or PNG sequence. Preview is only a 5 Hz JPEG and pauses during recording. `recorder.yaml:28`, `recorder_node.py:237`.
- **E2 — CONFIRMED:** There is no plugin system or calibration CLI. Practical extension points are a new recorder command subscriber, the recorder’s latest-state/camera buffers, and the existing recording lifecycle callback. `recorder.py:206`, `recorder_node.py:388`.
- **E3 — CONFIRMED:** Colour is RGB8, 1920×1080 at 30 fps. Auto-exposure priority is disabled, but auto-exposure itself remains active unless fixed exposure and optionally gain are configured. `recorder.yaml:14`, `cameras.py:378`.

## F. Metadata Problems

- **F4 — CONFIRMED:** The rotation action entries are zero because yaw is never commanded, `cmd_q7` is stored separately, and `q7_to_yaw` is false. `recorder.yaml:66`, `schema.py:110`.
- **F5 — CONFIRMED:** `camera_fps` is a live average over the last 90 colour arrivals. `fps_report.mean_fps` is episode-specific and calculated as $(N-1)/(t_N-t_1)$ with separate stream and device/host time handling. They measure different windows and cannot equal frames divided by episode duration. `cameras.py:190`, `fps_monitor.py:228`.
- **F6 — CONFIRMED:** DS3 is a historical/hard-coded product label; the input driver and calibration workflow actually support PS4 DualShock 4 device names. `recorder_node.py:72`, `ds3_joy.py:46`.
- **F7 — CONFIRMED:** The `.lock` file is never unlinked. It is an advisory-lock pathname; the stale PID text does not lock anything after process death. Normal shutdown closes the lock but intentionally leaves the file. `writer.py:32`, `writer.py:51`.

## G. Environment

- **G1 — CONFIRMED/INFERRED:** Ubuntu 20.04 PREEMPT_RT, ROS 1 Noetic, ROS 2 Humble, Python 3.8; `libfranka 0.9.0`, `franka_ros 0.10.1`, `pyrealsense2 2.55.1.6486`, OpenCV 4.10.0, h5py 3.11.0. Python 3.8 is inferred from the installed package path. NumPy is system-provided but no exact version is recorded. `README.md:17`, `SKILL.md:28`.
- **G2 — CONFIRMED:** An isolated offline-processing environment can coexist because the requested packages do not belong to the recorder environment. However, a Python 4.13/OpenCV environment compatible with Python 3.8 must be verified, and it should not open cameras concurrently with the recorder.
- **G3 — CONFIRMED:** Recorded files remain under `~/libero_datasets` and are copied off with `scp`. No shared-drive or USB-copy workflow is defined. `PROMPT_REAL_ROBOT_RAW_DATA.md:17`.

## Integration Options

1. **Recorder calibration mode — medium effort, lowest risk.** Add a command subscriber, rest-duration check, PNG writers, and JSONL append. No extra robot connection or second camera owner.
2. **Recorder snapshot service plus separate processing process — medium effort, low risk.** Recorder owns cameras and copies only requested frames; the second process performs calibration or file handling. Requires defining a request/result protocol.
3. **Slow calibration episodes and offline extraction — low effort, higher data risk.** Reuses the existing recorder and avoids contention, but colour is H.264, paired robot samples are only 20 Hz, and registered depth is limited to 128×128.

## Suggested Fixes

- Correct and version-control the serial-to-role mapping.
- Add gripperless operation: suppress gripper stream requirements and metadata when no Hand is installed.
- Add the still-capture command and lossless PNG output.
- Add plausibility checks and provenance for registered depth near 65.4 m.
- Decide whether joint 7 should enter yaw actions or remain explicitly separate.
- Define `camera_fps` as a compatibility/live metric and use `fps_report` for episode claims.
- Use detected controller model in dataset metadata.
- Document `.lock` as an inert pathname, or implement race-aware cleanup on graceful close.
- Populate extrinsics through a real ChArUco procedure, including parent/frame convention.

## Owner Questions

- Was the affected episode recorded from this exact checkout and configuration?
- Was 65,400 mm observed in HDF5 depth or after decoding the FFV1 depth video?
- Can the board/flange station be moved with PS4 roll/pitch only, or is external guiding mode required?
- Which Franka Desk end-effector profile will represent the hand-free flange/board assembly?
- Should wrist extrinsics use parent `panda_link8`, and should the transform map robot frame to the RealSense optical frame exactly as documented?.
