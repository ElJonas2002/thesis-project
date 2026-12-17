#!/usr/bin/env python3
"""Recommended stations for W9.2-W9.4: JSON lists and an HTML page with figures.

    env -u PYTHONPATH .venv/bin/python plan_stations.py [--out .]   (about 6 minutes)

Writes ``stations/o9_head_stations.json``, ``stations/o10_wrist_stations.json`` and
``STATION_PLAN.html``. The geometry is assumed (see handeye/stations.py): match each station
by the camera view, not by the drawn arm.
"""
import argparse
import base64
import datetime as dt
import html
import json
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from handeye import geometry as g  # noqa: E402
from handeye import metrics, solve, stations as st, synthetic  # noqa: E402
from handeye.board import FLANGE_BOARD, TABLE_BOARD  # noqa: E402

K, SIZE = synthetic.K_D435, synthetic.SIZE_D435
ROLE_COLOUR = {'fit': '#2563eb', 'holdout': '#d97706', 'repeat': '#7c3aed'}
ROLE_TEXT = {'fit': 'fit', 'holdout': 'held out', 'repeat': 'repeat of S01'}


def outer_corners(spec):
    w, h = spec.size_m
    return np.array([[0, 0, 0], [w, 0, 0], [w, h, 0], [0, h, 0]], float)


def project(T_cam_x, pts):
    p = g.apply(T_cam_x, pts)
    return p[:, :2] / p[:, 2:3] @ K[:2, :2].T + K[:2, 2], p[:, 2]


def direction_word(v):
    """Image direction (x right, y down) as a word."""
    a = np.degrees(np.arctan2(-v[1], v[0])) % 360
    words = ['right', 'upper right', 'top', 'upper left', 'left', 'lower left', 'bottom',
             'lower right']
    return words[int(((a + 22.5) % 360) // 45)]


def describe(setup, s, spec):
    """Plain instructions the operator can match on the live view."""
    B = s.T_cam_board
    uv, z = project(B, outer_corners(spec))
    centre_uv, centre_z = project(B, spec.centre[None])
    mids = (uv + np.roll(uv, -1, axis=0)) / 2
    mid_z = (z + np.roll(z, -1)) / 2
    far = mids[int(np.argmax(mid_z))] - centre_uv[0]
    edge = uv[1] - uv[0]  # board x axis in the image
    roll = (np.degrees(np.arctan2(edge[1], edge[0])) + 180) % 360 - 180
    u, v = centre_uv[0][0] / SIZE[0] * 100, centre_uv[0][1] / SIZE[1] * 100
    view_deg = np.degrees(np.arccos(abs(B[:3, 2] @ B[:3, 3]) / np.linalg.norm(B[:3, 3])))
    if setup == solve.EYE_TO_HAND:
        return (f'Board centre at {u:.0f} % across, {v:.0f} % down the head image, about '
                f'{centre_z[0]:.2f} m from the camera. Tilted {view_deg:.0f}° to the camera, '
                f'its {direction_word(far)} edge farther away. Long edge at {roll:+.0f}° in '
                'the image.')
    T_base_cam = st.table_scene()[1] @ g.invert(B)
    centre_base = g.apply(st.table_scene()[1], spec.centre[None])[0]
    off = T_base_cam[:3, 3] - centre_base
    side = ('the robot side' if off[0] < -0.03 else 'the far side' if off[0] > 0.03 else '')
    lat = ("the robot's left" if off[1] > 0.03 else "the robot's right" if off[1] < -0.03 else '')
    where = ' and '.join(w for w in (side, lat) if w) or 'straight above'
    return (f'Wrist camera about {centre_z[0]:.2f} m from the board centre, {where} of it, '
            f'seeing the board at {view_deg:.0f}°. Board centre at {u:.0f} % across, '
            f'{v:.0f} % down the wrist image; long edge at {roll:+.0f}°; '
            f'{direction_word(far)} edge farthest.')


def camera_view(spec, B, label, size=(480, 270)):
    img = cv.cvtColor(synthetic.render(spec, B, K, SIZE, background=200), cv.COLOR_GRAY2BGR)
    uv, _ = project(B, outer_corners(spec))
    cv.polylines(img, [np.round(uv).astype(np.int32).reshape(-1, 1, 2)], True, (40, 160, 40), 6)
    for x in (SIZE[0] // 3, 2 * SIZE[0] // 3):
        cv.line(img, (x, 0), (x, SIZE[1]), (170, 170, 170), 2)
    for y in (SIZE[1] // 3, 2 * SIZE[1] // 3):
        cv.line(img, (0, y), (SIZE[0], y), (170, 170, 170), 2)
    cv.rectangle(img, (0, 0), (SIZE[0] - 1, SIZE[1] - 1), (60, 60, 60), 6)
    cv.putText(img, label, (30, 80), cv.FONT_HERSHEY_SIMPLEX, 2.2, (30, 30, 30), 5, cv.LINE_AA)
    small = cv.resize(img, size, interpolation=cv.INTER_AREA)
    ok, buf = cv.imencode('.jpg', small, [cv.IMWRITE_JPEG_QUALITY, 82])
    return 'data:image/jpeg;base64,' + base64.b64encode(buf).decode()


def arm_svg(setup, s, spec, w=230, h=190):
    """Side (x-z) and top (x-y) sketches of the arm, board and camera."""
    pts = st.joint_positions(s.q)
    if setup == solve.EYE_TO_HAND:
        T_base_cam, T_fb = st.head_scene(spec)
        board = g.apply(s.T_base_flange @ T_fb, outer_corners(spec))
        cam = T_base_cam[:3, 3]
        look = g.apply(s.T_base_flange @ T_fb, spec.centre[None])[0]
    else:
        T_fc, T_bb = st.table_scene()
        board = g.apply(T_bb, outer_corners(spec))
        cam = (s.T_base_flange @ T_fc)[:3, 3]
        look = g.apply(T_bb, spec.centre[None])[0]

    def panel(ax, title, x0):
        # x horizontal; second axis up (z) or sideways (y, drawn upwards = robot's left).
        lo = np.array([-0.35, -0.05]) if ax == 2 else np.array([-0.35, -0.6])
        hi = np.array([1.40, 1.15]) if ax == 2 else np.array([1.40, 0.6])
        sc = min((w - 20) / (hi[0] - lo[0]), (h - 30) / (hi[1] - lo[1]))

        def m(p):
            return x0 + 10 + (p[0] - lo[0]) * sc, h - 10 - (p[ax] - lo[1]) * sc
        out = [f'<text x="{x0 + 10}" y="14" class="t">{title}</text>']
        if ax == 2:
            a, b = m((lo[0], 0, 0)), m((hi[0], 0, 0))
            out.append(f'<line x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}" class="table"/>')
        poly = ' '.join(f'{x:.1f},{y:.1f}' for x, y in map(m, pts))
        out.append(f'<polyline points="{poly}" class="arm"/>')
        out += [f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.2" class="joint"/>' for x, y in map(m, pts)]
        bp = ' '.join(f'{x:.1f},{y:.1f}' for x, y in map(m, board))
        out.append(f'<polygon points="{bp}" class="board"/>')
        c, lk = m(cam), m(look)
        out.append(f'<line x1="{c[0]:.1f}" y1="{c[1]:.1f}" x2="{lk[0]:.1f}" y2="{lk[1]:.1f}" class="ray"/>')
        out.append(f'<rect x="{c[0] - 4:.1f}" y="{c[1] - 4:.1f}" width="8" height="8" class="cam"/>')
        return out

    parts = panel(2, 'side (x–z)', 0) + panel(1, 'top (x–y)', w)
    return (f'<svg viewBox="0 0 {2 * w} {h}" width="{2 * w}" height="{h}" class="arm-svg">'
            + ''.join(parts) + '</svg>')


def overview_svg(setup, stations, spec, w=480, h=270):
    """All stations: board centres in the image, coloured by role, with tilt direction."""
    sx, sy = w / SIZE[0], h / SIZE[1]
    out = [f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" class="ov">',
           f'<rect x="0" y="0" width="{w}" height="{h}" class="frame"/>']
    for s in stations:
        if s.role == 'repeat':
            continue
        uv, _ = project(s.T_cam_board, outer_corners(spec))
        poly = ' '.join(f'{x * sx:.1f},{y * sy:.1f}' for x, y in uv)
        out.append(f'<polygon points="{poly}" fill="none" stroke="{ROLE_COLOUR[s.role]}" '
                   'stroke-opacity="0.55" stroke-width="1.2"/>')
        c = uv.mean(axis=0)
        out.append(f'<text x="{c[0] * sx:.1f}" y="{c[1] * sy + 3:.1f}" class="n" '
                   f'fill="{ROLE_COLOUR[s.role]}">{s.index}</text>')
    out.append('</svg>')
    return ''.join(out)


def station_json(setup, stations, spec):
    return {
        'plan': 'PLAN-DSQ-06', 'setup': setup, 'board': spec.as_dict(),
        'created': dt.datetime.now().astimezone().isoformat(timespec='seconds'),
        'note': 'Geometry assumed (head camera pose, wrist mount). Match the camera view; the '
                'joint angles are a hint only, never a command.',
        'stations': [{'id': f'S{s.index:02d}', 'role': s.role, 'instruction': describe(setup, s, spec),
                      'target': {k: (np.round(v, 3).tolist() if isinstance(v, (tuple, list, np.ndarray))
                                     else round(float(v), 3)) for k, v in s.target.items()},
                      'q_hint_deg': np.round(np.degrees(s.q), 1).tolist()}
                     for s in stations],
    }


def section(setup, stations, spec, title, intro, summary):
    cards = []
    for s in stations:
        label = f'S{s.index:02d}'
        jd = ', '.join(f'{v:.0f}' for v in np.degrees(s.q))
        cards.append(
            f'<div class="card"><div class="hd"><b>{label}</b>'
            f'<span class="role" style="background:{ROLE_COLOUR[s.role]}">{ROLE_TEXT[s.role]}</span></div>'
            f'<img src="{camera_view(spec, s.T_cam_board, label)}" alt="{label} camera view">'
            f'<p>{html.escape(describe(setup, s, spec))}</p>'
            f'{arm_svg(setup, s, spec)}'
            f'<p class="q">Arm hint, joints 1–7 (deg): {jd}</p></div>')
    rows = ''.join(f'<tr><td>{html.escape(k)}</td><td>{html.escape(str(v))}</td></tr>'
                   for k, v in summary.items())
    return (f'<section><h2>{title}</h2>{intro}<table class="sum">{rows}</table>'
            f'<h3>All stations in the camera image</h3>{overview_svg(setup, stations, spec)}'
            '<p class="legend"><span style="color:#2563eb">■ fit</span> '
            '<span style="color:#d97706">■ held out</span> (the last station repeats S01)</p>'
            f'<h3>Stations in visiting order</h3><div class="grid">{"".join(cards)}</div></section>')


def summarise(setup, stations, spec):
    fit = [s for s in stations if s.role == 'fit']
    A = np.array([s.T_base_flange for s in fit])
    span = metrics.rotation_span_deg(A)
    pred = st.predict(setup, spec, stations, trials=20)
    q = np.array([s.q for s in stations[:-1]])
    steps = np.degrees(np.abs(np.diff(q, axis=0)).max(axis=1))
    dists = [s.target['distance_m'] for s in stations]
    return {
        'Stations': f"{len(fit)} fit + {sum(s.role == 'holdout' for s in stations)} held out + 1 repeat",
        'Rotation span of the fit stations (3 axes)': ', '.join(f'{x:.0f}°' for x in span)
        + ' (plan: ≥ 30° on 2 axes)',
        'Distance range': f'{min(dists):.2f}–{max(dists):.2f} m',
        'Predicted error (synthetic, optimistic)':
            f"{pred['translation_mm_median']:.2f} mm / {pred['rotation_deg_median']:.3f}° median; "
            f"{pred['translation_mm_p90']:.2f} mm / {pred['rotation_deg_p90']:.3f}° p90",
        'Largest joint move between stations (hint postures)':
            f'median {np.median(steps):.0f}°, max {steps.max():.0f}°',
    }


CSS = """
body{font-family:system-ui,sans-serif;margin:0;color:#1f2937;background:#f8fafc}
main{max-width:1180px;margin:auto;padding:24px}
h1{font-size:1.6rem;margin:.2em 0}h2{margin-top:2.2em;border-bottom:2px solid #e5e7eb;padding-bottom:.2em}
.note{background:#fff7ed;border-left:4px solid #d97706;padding:10px 14px;margin:14px 0}
.rules li{margin:.25em 0}
table.sum{border-collapse:collapse;margin:10px 0;background:#fff}
table.sum td{border:1px solid #e5e7eb;padding:5px 9px;font-size:.92rem}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(470px,1fr));gap:14px}
.card{background:#fff;border:1px solid #e5e7eb;border-radius:8px;padding:10px}
.card img{width:100%;border-radius:4px;display:block}
.card p{font-size:.88rem;margin:.5em 0}.card p.q{color:#6b7280;font-size:.8rem}
.hd{display:flex;justify-content:space-between;align-items:center;margin-bottom:6px}
.role{color:#fff;font-size:.75rem;padding:2px 8px;border-radius:10px}
svg .t{font-size:10px;fill:#6b7280}svg .table{stroke:#9ca3af;stroke-width:1.5}
svg .arm{fill:none;stroke:#374151;stroke-width:3;stroke-linejoin:round}
svg .joint{fill:#f59e0b}svg .board{fill:#10b981;fill-opacity:.35;stroke:#047857}
svg .cam{fill:#ef4444}svg .ray{stroke:#ef4444;stroke-dasharray:3 3}
svg.ov{background:#fff;border:1px solid #9ca3af}svg .frame{fill:none;stroke:#6b7280}
svg .n{font-size:9px;text-anchor:middle;font-weight:600}
.legend{font-size:.85rem}
.howto{background:#fff;border:1px solid #e5e7eb;border-left:4px solid #2563eb;border-radius:8px;padding:6px 18px 12px;margin:16px 0}
.howto h3{margin:.9em 0 .3em}.howto li{margin:.3em 0}
pre{background:#111827;color:#e5e7eb;padding:8px 12px;border-radius:6px;overflow-x:auto;font-size:.85rem;margin:.4em 0}
table.cfg{border-collapse:collapse;margin:6px 0}
table.cfg th,table.cfg td{border:1px solid #e5e7eb;padding:4px 9px;font-size:.9rem;text-align:left;vertical-align:top}
kbd{border:1px solid #9ca3af;border-bottom-width:2px;border-radius:4px;padding:0 5px;font-size:.85rem;background:#f9fafb}
"""

# Start-up and capture steps, at the top of the page (plan section 12, C-6 and C-7).
HOWTO = """<section class="howto"><h2 style="margin-top:.6em">Start-up and capture: do this first</h2>
<h3>Once: copy the tools to the lab PC</h3>
<pre>scp -r scripts/calibration/{capture_stations.py,handeye,stations} &lt;lab PC&gt;:~/calibration/</pre>
<p>The tool uses the lab PC's own Python 3.8, ROS, <code>pyrealsense2</code> and OpenCV; it installs nothing.</p>
<h3>1. Prepare the robot</h3>
<table class="cfg"><tr><th></th><th>W9.3: head camera (O9)</th><th>W9.4: wrist camera (O10)</th></tr>
<tr><td>Hand and camera support</td><td>Both <b>off</b> (the support is loose without the hand's bolts). Board plate taped to the bare flange</td>
<td>Both <b>on</b> and tightened. Then never take them apart again</td></tr>
<tr><td>Franka Desk end effector</td><td>"User defined", with the <b>weighed</b> plate mass, centre on the flange axis about 2 mm out. With "None" the arm sinks when you press the guide buttons (manual p. 127)</td>
<td>The hand profile used for teleop</td></tr>
<tr><td>Board</td><td>Flange board, 6 × 4 squares of 30 mm</td><td>calib.io board flat on the table, still for the whole session</td></tr>
<tr><td><code>load_gripper</code></td><td><code>false</code></td><td><code>true</code></td></tr></table>
<p><b>Stop the recorder and teleop first.</b> The recorder holds both cameras, the teleop launch needs the gripper, and the robot takes only one FCI client at a time.</p>
<p><b>In Desk</b> (<code>https://&lt;robot IP&gt;</code>), in this order: (a) set the end effector (Admin → End effector); (b) unlock the joints (padlock in the sidebar); (c) top-right menu → <b>Activate FCI</b>, and leave its pop-up open.</p>
<h3>2. Terminal 1: robot driver (reads the state, commands nothing)</h3>
<pre>source /opt/ros/noetic/setup.bash
source &lt;teleop workspace&gt;/devel/setup.bash     # the workspace that holds franka_ros (or install/setup.bash)
rospack find franka_control                    # must print a path; "not found" = wrong or missing workspace
roslaunch franka_control franka_control.launch robot_ip:=&lt;robot IP&gt; load_gripper:=false   # true for O10</pre>
<p>If <code>roslaunch</code> says "is neither a launch file in package franka_control…", the workspace isn't sourced in this terminal.</p>
<p><b>If it says "libfranka: Connection to FCI refused"</b> (not solved yet, 2026-12-16), check:</p>
<ol>
<li><code>robot_ip</code> is the IP teleop uses: the <b>Control</b> box's IP, not the arm-base port that serves Desk;</li>
<li>nothing else holds FCI: <code>ps aux | grep -Ei "franka|teleop" | grep -v grep</code> and <code>docker ps</code>;</li>
<li>the FCI port answers: <code>nc -zv &lt;robot IP&gt; 1337</code>;</li>
<li>Desk still shows FCI as active, with the joints unlocked.</li></ol>
<p>Check that the state arrives (about 30 Hz), also while you guide the arm:</p>
<pre>rostopic hz /franka_state_controller/franka_states</pre>
<h3>3. Terminal 2: capture tool</h3>
<pre>cd ~/calibration
python3 capture_stations.py head  --square-mm &lt;measured&gt; --desk-end-effector "user defined &lt;mass&gt; kg"   # O9
python3 capture_stations.py wrist --square-mm 24.0 --desk-end-effector "Franka Hand"            # O10</pre>
<p>Measure 5 squares of the printed flange board with calipers, then divide by 5. Each run makes a new folder under <code>sessions/</code>. Pass <code>--out</code> to continue an existing one. With no display, add <code>--no-window</code> and type the key letters, then Enter.</p>
<h3>4. At each station</h3>
<ol>
<li>The window shows the planned station (from this page) and its <b>target</b> line: distance, tilt and where the board centre should sit.</li>
<li>Hand-guide the arm until the <b>seen</b> line (green) is close to the target. Close is enough: a few cm and degrees.</li>
<li>Let go. Wait until the line <b>robot: at rest</b> turns green.</li>
<li>Press <kbd>Space</kbd>. The tool waits for a still arm and a fresh camera frame, saves, and moves to the next station. If the arm moved or the camera is wrong, it says "not saved"; try again.</li>
<li>A warning that the solver will reject a view means the board is too flat-on, too steep or partly hidden. Press <kbd>U</kbd> to undo it, adjust, and save again.</li></ol>
<p>Keys: <kbd>Space</kbd> save · <kbd>N</kbd>/<kbd>P</kbd> next/previous station · <kbd>U</kbd> undo the last save · <kbd>Q</kbd> quit. Held-out and repeat stations are marked from the plan automatically.</p>
<h3>5. After the session</h3>
<pre>scp -r &lt;lab PC&gt;:~/calibration/sessions/&lt;folder&gt; scripts/calibration/sessions/
env -u PYTHONPATH .venv/bin/python solve_stations.py sessions/&lt;folder&gt;     # on the analysis PC</pre>
<p>After O9, set Desk back to the hand profile before teleop.</p></section>
"""



def page(sections, cross_view):
    now = dt.datetime.now().astimezone().strftime('%Y-%m-%d %H:%M %Z')
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Calibration stations — PLAN-DSQ-06</title>
<style>{CSS}</style></head><body><main>
<h1>Calibration stations for W9.2–W9.4</h1>
<p>Plan PLAN-DSQ-06 (head camera O9, wrist camera O10). Generated {now} by
<code>scripts/calibration/plan_stations.py</code>.</p>
{HOWTO}<div class="note"><b>The geometry is assumed.</b> The head-camera pose and the wrist-camera mount
are what we are calibrating, so these stations use a plausible guess: head camera at
{tuple(synthetic.HEAD_EYE)} m looking at {tuple(synthetic.HEAD_TARGET)} m; wrist camera 6.5 cm off the
flange axis, looking along it; table board centred near ({synthetic.TABLE_T_BASE_BOARD_XY[0] + TABLE_BOARD.size_m[0] / 2:.2f},
{synthetic.TABLE_T_BASE_BOARD_XY[1] - TABLE_BOARD.size_m[1] / 2:.2f}) m. <b>Match each station by its camera view</b>
(where the board sits, how far, which edge is farther). The arm drawings and joint angles are only
a hint: any arm posture that gives the same view is just as good. Nothing here commands the robot.</div>
<h2>Rules for every station</h2><ul class="rules">
<li>The whole board must be in the image, tilted 15–45° to the camera. A board seen straight on is rejected (two possible poses).</li>
<li>Same lighting for the whole session; no glare on the board.</li>
<li>Do O9 <b>before</b> O10 (plan §11, C-4). Take the session in one go, without long pauses (tape creep).</li>
<li>Keep failed stations: the solver drops them with a reason.</li></ul>
<h2>W9.2 — dry run of the capture tool</h2>
<p>With the hand on (no extra setup), run <code>capture_stations.py wrist</code> and save stations
<b>S01–S03 of W9.4</b>. Check:</p>
<ul>
<li><code>session.yaml</code> names camera 926522071805 and its image shows the moving view (head = 927522073086, fixed);</li>
<li>the PNGs are 1920 × 1080;</li>
<li>each line of <code>stations.jsonl</code> has 7 joint angles in radians;</li>
<li>the state kept arriving while you guided the arm.</li></ul>
<p>For the cross-check (plan §4, option B), the head camera should also see the table board
during W9.4. Under the assumed geometry the board sits at the bottom edge of the head image
(below). So <b>before W9.4, place the table board where the head camera sees it whole</b>, and keep
it still for the whole session. The wrist stations are relative to the board, so they move with it.
The capture tool doesn't take these head views yet; that is a later step.</p>
<img src="{cross_view}" alt="head camera view of the table board" style="max-width:480px;border-radius:4px">
{''.join(sections)}
</main></body></html>
"""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('--out', default=str(Path(__file__).resolve().parent))
    args = ap.parse_args(argv)
    out = Path(args.out)
    (out / 'stations').mkdir(parents=True, exist_ok=True)
    sections = []
    for setup, spec, key, title, intro in (
        (solve.EYE_TO_HAND, FLANGE_BOARD, 'o9_head', 'W9.3 — head camera (O9, eye-to-hand)',
         '<p>Board on the flange (gripper off). The figures show the <b>head camera</b> view.</p>'),
        (solve.EYE_IN_HAND, TABLE_BOARD, 'o10_wrist', 'W9.4 — wrist camera (O10, eye-in-hand)',
         '<p>The calib.io board flat on the table, about 0.5 m in front of the base. The figures '
         'show the <b>wrist camera</b> view.</p>'),
    ):
        stations = st.plan(setup, spec)
        (out / 'stations' / f'{key}_stations.json').write_text(
            json.dumps(station_json(setup, stations, spec), indent=1))
        sections.append(section(setup, stations, spec, title, intro,
                                summarise(setup, stations, spec)))
        print(f'{key}: {len(stations)} stations')
    T_base_cam = st.head_scene(FLANGE_BOARD)[0]
    cross = camera_view(TABLE_BOARD, g.invert(T_base_cam) @ st.table_scene()[1], 'head: table board')
    (out / 'STATION_PLAN.html').write_text(page(sections, cross))
    print(out / 'STATION_PLAN.html')
    return 0


if __name__ == '__main__':
    sys.exit(main())
