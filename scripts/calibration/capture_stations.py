#!/usr/bin/env python3
"""Capture calibration stations on the lab PC (W9.2). Run it with the recorder stopped.

    # Terminal 1: the robot driver only (franka_ros), not the teleop launch.
    roslaunch franka_control franka_control.launch robot_ip:=<robot IP> load_gripper:=false
    #   (O9, hand off; for O10, with the hand on, use load_gripper:=true)
    # Terminal 2:
    python3 capture_stations.py head     # O9, board on the flange, head camera
    python3 capture_stations.py wrist    # O10, board on the table, wrist camera

Move the arm by hand-guiding. At each station, let go and press SPACE: the tool waits until
the arm has been still for 0.5 s, then saves the colour image (PNG), the depth aligned to
colour (16-bit PNG, mm, 0 = invalid), the joint angles and the robot's own flange pose.

Keys: SPACE save   N next planned station   P previous   U undo last   Q quit.
Without a display (or with --no-window), type the key letter and press Enter instead.

This tool never commands the robot; it only reads the state topic.
Runs on the lab PC's system Python 3.8 with rospy, franka_msgs, pyrealsense2, OpenCV >= 4.2,
numpy and PyYAML. It installs nothing.
"""
import argparse
import datetime as dt
from pathlib import Path
import queue
import sys
import threading
import time

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from handeye import capture as hc  # noqa: E402
from handeye.board import FLANGE_BOARD, TABLE_BOARD  # noqa: E402

HERE = Path(__file__).resolve().parent
# Serials from the teleop HDF5 and the image check (audit F11): head = fixed view.
ROLES = {
    'head': {'setup': 'eye_to_hand', 'serial': '927522073086', 'board': FLANGE_BOARD,
             'plan': HERE / 'stations' / 'o9_head_stations.json'},
    'wrist': {'setup': 'eye_in_hand', 'serial': '926522071805', 'board': TABLE_BOARD,
              'plan': HERE / 'stations' / 'o10_wrist_stations.json'},
}
STATE_TOPIC = '/franka_state_controller/franka_states'


class RosRobot(object):
    """Feeds ``franka_msgs/FrankaState`` messages into a RestDetector, stamped on arrival."""

    def __init__(self, topic, detector):
        import rospy
        from franka_msgs.msg import FrankaState
        rospy.init_node('calibration_capture', anonymous=True, disable_signals=True)

        def on_state(m):
            detector.add(hc.RobotSample(time.monotonic(), np.array(m.q), np.array(m.dq),
                                        np.array(m.O_T_EE), np.array(m.F_T_EE),
                                        int(m.robot_mode)))
        self.sub = rospy.Subscriber(topic, FrankaState, on_state, queue_size=100,
                                    tcp_nodelay=True)


class RealSenseCamera(object):
    """One RealSense camera, opened by serial: colour plus depth aligned to colour."""

    def __init__(self, serial, size=(1920, 1080), depth_size=(1280, 720), fps=30, warmup=30):
        import pyrealsense2 as rs
        self.rs = rs
        found = [d.get_info(rs.camera_info.serial_number) for d in rs.context().query_devices()]
        if serial not in found:
            raise SystemExit('camera {} not found (connected: {}). Is the recorder still '
                             'running? It holds the cameras.'.format(serial, found or 'none'))
        cfg = rs.config()
        cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.color, size[0], size[1], rs.format.bgr8, fps)
        cfg.enable_stream(rs.stream.depth, depth_size[0], depth_size[1], rs.format.z16, fps)
        self.pipe = rs.pipeline()
        profile = self.pipe.start(cfg)
        device = profile.get_device()
        self.serial = device.get_info(rs.camera_info.serial_number)
        self.depth_scale = device.first_depth_sensor().get_depth_scale()
        self.align = rs.align(rs.stream.color)
        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.K = [[intr.fx, 0.0, intr.ppx], [0.0, intr.fy, intr.ppy], [0.0, 0.0, 1.0]]
        self.D = [float(c) for c in intr.coeffs]
        self.info = {
            'model': device.get_info(rs.camera_info.name),
            'firmware': device.get_info(rs.camera_info.firmware_version),
            'usb': device.get_info(rs.camera_info.usb_type_descriptor),
            'distortion_model': str(intr.model), 'width': intr.width, 'height': intr.height,
            'depth_scale_m': self.depth_scale, 'depth_size': list(depth_size), 'fps': fps,
            'pyrealsense2': getattr(rs, '__version__', 'unknown'),
        }
        for _ in range(warmup):  # let auto-exposure settle
            self.pipe.wait_for_frames(5000)

    def next_frame(self):
        frames = self.pipe.wait_for_frames(5000)
        t = time.monotonic()
        frames = self.align.process(frames)
        color = np.asanyarray(frames.get_color_frame().get_data()).copy()
        raw = np.asanyarray(frames.get_depth_frame().get_data()).astype(np.float64)
        depth = np.clip(np.round(raw * self.depth_scale * 1000.0), 0, 65535).astype(np.uint16)
        return hc.Frame(t, color, depth, self.serial)

    def close(self):
        self.pipe.stop()


class Keys(object):
    """Key presses from the preview window, or from the terminal if there is no window."""

    def __init__(self, window):
        self.window = window
        self.typed = queue.Queue()
        if not window:
            def read():
                for line in sys.stdin:
                    self.typed.put((line.strip()[:1] or ' ').lower())
            threading.Thread(target=read, daemon=True).start()

    def show(self, image):
        if self.window:
            cv.imshow('calibration capture', image)

    def get(self):
        if self.window:
            k = cv.waitKey(1) & 0xFF
            return None if k == 255 else chr(k).lower()
        try:
            return self.typed.get_nowait()
        except queue.Empty:
            return None


def has_display():
    try:
        cv.namedWindow('calibration capture', cv.WINDOW_NORMAL)
        return True
    except cv.error:
        return False


def target_text(station):
    t = station.get('target') or {}
    return 'target: {:.2f} m, tilt {:.0f} deg, centre at {:.0f}% / {:.0f}%'.format(
        t.get('distance_m', 0), t.get('tilt_deg', 0), 100 * t.get('image_u', 0),
        100 * t.get('image_v', 0))


def view_text(view):
    p = view['pose']
    if not view['checked']:
        return 'seen: ' + view['reason']
    if p is None:
        return 'seen: {} corners, {}'.format(view['corners'], view['reason'])
    return 'seen:   {:.2f} m, tilt {:.0f} deg, centre at {:.0f}% / {:.0f}%  ({} corners)'.format(
        p['distance_m'], p['tilt_deg'], 100 * p['image_u'], 100 * p['image_v'], view['corners'])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('role', choices=sorted(ROLES))
    ap.add_argument('--out', help='session folder (default: sessions/<role>_<date>_<time>)')
    ap.add_argument('--serial', help='camera serial (default: the one for the role)')
    ap.add_argument('--square-mm', type=float, required=True,
                    help='printed square size, measured with calipers (mm)')
    ap.add_argument('--marker-mm', type=float, help='printed marker size, measured (mm)')
    ap.add_argument('--topic', default=STATE_TOPIC, help='FrankaState topic')
    ap.add_argument('--plan', help='planned stations JSON (default: stations/ for the role)')
    ap.add_argument('--desk-end-effector', required=True,
                    help='end effector set in Franka Desk, for the record (e.g. "none", '
                         '"user defined 0.09 kg", "Franka Hand")')
    ap.add_argument('--notes', default='')
    ap.add_argument('--no-window', action='store_true', help='keys from the terminal')
    args = ap.parse_args(argv)

    role = ROLES[args.role]
    serial = args.serial or role['serial']
    spec = role['board'].measured(args.square_mm / 1000.0,
                                  args.marker_mm / 1000.0 if args.marker_mm else None)
    plan = hc.load_plan(args.plan or role['plan'])
    out = Path(args.out) if args.out else HERE / 'sessions' / '{}_{}'.format(
        args.role, dt.datetime.now().strftime('%Y%m%d_%H%M%S'))

    detector = hc.RestDetector()
    RosRobot(args.topic, detector)
    camera = RealSenseCamera(serial)
    cam_record = {'serial': camera.serial, 'role': args.role, 'width': camera.info['width'],
                  'height': camera.info['height'], 'K': camera.K, 'D': camera.D,
                  'device': camera.info}
    capture_record = {'tool': 'capture_stations.py', 'state_topic': args.topic,
                      'desk_end_effector': args.desk_end_effector,
                      'rest': {'dq_max_rad_s': hc.REST_DQ, 'seconds': hc.REST_SECONDS,
                               'q_spread_rad': hc.MAX_Q_SPREAD},
                      'python': sys.version.split()[0], 'opencv': cv.__version__,
                      'numpy': np.__version__, 'plan': str(args.plan or role['plan'])}
    writer = hc.SessionWriter(out, role['setup'], cam_record, spec, args.notes, capture_record)
    capturer = hc.Capturer(detector, camera, writer, time.monotonic, spec, camera.K, camera.D)
    K_half = np.array(camera.K) * np.array([[0.5], [0.5], [1.0]])
    preview_detector = hc.BoardDetector(spec)
    if not preview_detector.full:
        print('OpenCV {}: no ChArUco detector, so the preview shows markers only and does not '
              'check the board pose. The solver checks it later.'.format(cv.__version__))
    keys = Keys(window=not args.no_window and has_display())
    print('session: {}\ncamera {} ({}), {} stations planned'.format(
        out, camera.serial, camera.info['model'], len(plan)))
    if not keys.window:
        print('no window: type s (save), n, p, u or q, then Enter')

    index = min(len(writer.stations), len(plan) - 1)
    message = 'ready'
    try:
        while True:
            frame = camera.next_frame()
            gray = cv.cvtColor(cv.resize(frame.color, None, fx=0.5, fy=0.5,
                                         interpolation=cv.INTER_AREA), cv.COLOR_BGR2GRAY)
            view = hc.board_view(gray, spec, K_half, camera.D, preview_detector)
            rest, why = detector.rest(time.monotonic())
            station = plan[index]
            lines = [
                ('station {} of {} ({}), {} saved'.format(station['id'], len(plan),
                                                          station['role'], len(writer.stations)),
                 (255, 255, 255)),
                (target_text(station), (255, 255, 0)),
                (view_text(view), (0, 255, 0) if view['pose'] or (not view['checked'] and view['markers'])
                 else (0, 0, 255)),
                ('robot: ' + why, (0, 255, 0) if rest else (0, 165, 255)),
                (message, (255, 255, 255)),
            ]
            keys.show(hc.preview(frame.color, view, lines, points_scale=1.0))
            k = keys.get()
            if k in (' ', 's'):
                record, message = capturer.capture(holdout=station['role'] == 'holdout',
                                                   plan_station=station)
                print(message)
                if record is not None and index < len(plan) - 1:
                    index += 1
            elif k == 'n':
                index = min(index + 1, len(plan) - 1)
            elif k == 'p':
                index = max(index - 1, 0)
            elif k == 'u':
                last = writer.undo()
                message = 'removed station {}'.format(last['id']) if last else 'nothing to undo'
                print(message)
            elif k in ('q', '\x1b'):
                break
            elif k is None and not keys.window:
                time.sleep(0.05)
    finally:
        camera.close()
        cv.destroyAllWindows()
    print('{} stations in {}. Copy the folder to the analysis PC (scp -r) and run '
          'solve_stations.py on it.'.format(len(writer.stations), out))
    return 0


if __name__ == '__main__':
    sys.exit(main())
