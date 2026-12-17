"""ChArUco boards: specification, detection, board pose and a printable SVG.

Board frame (OpenCV): origin at the outer corner of the first square, x along the rows,
y along the columns, z into the board (away from a camera that sees the printed side).
Detection and pose rules come from the October calibration (calibration_utils.py).
"""
from dataclasses import asdict, dataclass, replace
import re

import cv2 as cv
import numpy as np

from .geometry import make_transform


@dataclass(frozen=True)
class BoardSpec:
    """Physical board. After printing, set ``square_m`` and ``marker_m`` to measured values."""

    squares_x: int
    squares_y: int
    square_m: float
    marker_m: float
    dictionary: str = '4X4_50'
    legacy_pattern: bool = False  # True: pre-4.6 layout (marker in the top-left square)
    first_id: int = 0  # marker IDs are first_id, first_id + 1, ...

    def board(self):
        aruco_dict = cv.aruco.getPredefinedDictionary(getattr(cv.aruco, 'DICT_' + self.dictionary))
        n = len(cv.aruco.CharucoBoard((self.squares_x, self.squares_y), 1.0, 0.5,
                                      aruco_dict).getIds())
        ids = np.arange(self.first_id, self.first_id + n, dtype=np.int32)
        if ids[-1] >= aruco_dict.bytesList.shape[0]:
            raise ValueError(f'{n} markers from ID {self.first_id} exceed DICT_{self.dictionary}')
        board = cv.aruco.CharucoBoard((self.squares_x, self.squares_y), self.square_m,
                                      self.marker_m, aruco_dict, ids)
        board.setLegacyPattern(self.legacy_pattern)
        return board

    @property
    def marker_bits(self):
        return int(re.match(r'(\d+)X', self.dictionary).group(1))

    @property
    def inner_corners(self):
        return (self.squares_x - 1) * (self.squares_y - 1)

    @property
    def size_m(self):
        return self.squares_x * self.square_m, self.squares_y * self.square_m

    @property
    def centre(self):
        w, h = self.size_m
        return np.array([w / 2.0, h / 2.0, 0.0])

    def as_dict(self):
        return asdict(self)

    def measured(self, square_m, marker_m=None):
        """The same board with printed sizes measured with calipers."""
        ratio = self.marker_m / self.square_m
        return replace(self, square_m=square_m, marker_m=marker_m or square_m * ratio)


# The calib.io board already in the lab (MULTICAM_SESION.md). Used fixed on the table (O10).
TABLE_BOARD = BoardSpec(11, 8, 0.024, 0.018, '4X4_50', legacy_pattern=True, first_id=0)
# Small board for the flange (O9): 180 x 120 mm. Chosen on 2026-12-15 from rendered views
# (blur 1.2 px, noise 4): it is detected in 100 % of views to 1.2 m at up to 40 deg tilt,
# where a 7x5 board of 22 mm squares drops to 0 %. IDs 50+ never clash with the table board.
FLANGE_BOARD = BoardSpec(6, 4, 0.030, 0.0225, '4X4_100', legacy_pattern=False, first_id=50)


@dataclass(frozen=True)
class Observation:
    """Detected corners of one image: IDs, pixel coordinates (N, 2), board points (N, 3)."""

    ids: np.ndarray
    image_points: np.ndarray
    object_points: np.ndarray


@dataclass(frozen=True)
class BoardPose:
    """``T_cam_board`` from one image, its reprojection RMS (px) and IPPE ambiguity ratio."""

    T: np.ndarray
    rms: float
    ambiguity: float


def detect(gray, spec, detector=None):
    """Corners of ``spec`` in a grey image, or None if fewer than 4 were found."""
    detector = detector or cv.aruco.CharucoDetector(spec.board())
    corners, ids, _, _ = detector.detectBoard(gray)
    if ids is None or len(ids) < 4:
        return None
    ids = ids.ravel().astype(int)
    obj = spec.board().getChessboardCorners()[ids].astype(np.float64)
    return Observation(ids, corners.reshape(-1, 2).astype(np.float64), obj)


def view_angle_deg(T_cam_board):
    """Angle between the board normal and the camera ray to the board: 0 = frontal."""
    t = T_cam_board[:3, 3]
    cos = abs(T_cam_board[:3, 2] @ t) / max(np.linalg.norm(t), 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, 0.0, 1.0))))


def board_pose(obs, K, D, min_corners=8, max_rms=1.0, min_ambiguity=1.5, max_view_deg=60.0):
    """
    ``(BoardPose, None)`` or ``(None, reason)``; reason is one of ``'few_corners'``,
    ``'ambiguous'``, ``'behind'``, ``'high_rms'``, ``'oblique'``.
    """
    if obs is None or len(obs.ids) < max(min_corners, 4):
        return None, 'few_corners'
    obj, img = obs.object_points, obs.image_points
    # A planar target has two IPPE solutions; a flat ratio means the view cannot tell them apart.
    _, rvecs, tvecs, errors = cv.solvePnPGeneric(obj, img, K, D, flags=cv.SOLVEPNP_IPPE)
    errors = np.ravel(errors)
    order = np.argsort(errors)
    ratio = float(errors[order[1]] / max(errors[order[0]], 1e-9)) if len(order) > 1 else np.inf
    if ratio < min_ambiguity:
        return None, 'ambiguous'
    rvec, tvec = cv.solvePnPRefineLM(obj, img, K, D, rvecs[order[0]], tvecs[order[0]])
    R, _ = cv.Rodrigues(rvec)
    t = tvec.ravel()
    if t[2] <= 0.0 or R[:, 2] @ t <= 0.0:
        return None, 'behind'
    projected, _ = cv.projectPoints(obj, rvec, tvec, K, D)
    rms = float(np.sqrt(np.mean(np.sum((projected.reshape(-1, 2) - img) ** 2, axis=1))))
    if rms > max_rms:
        return None, 'high_rms'
    T = make_transform(R, t)
    if view_angle_deg(T) > max_view_deg:
        return None, 'oblique'
    return BoardPose(T, rms, ratio), None


def _pitch_m(spec):
    """Largest pixel pitch (1/k mm) at which squares, markers and marker cells are whole pixels."""
    cells = spec.marker_bits + 2
    for k in range(1, 101):
        pitch = 1e-3 / k
        sizes = (spec.square_m / pitch, spec.marker_m / pitch, spec.marker_m / pitch / cells,
                 (spec.square_m - spec.marker_m) / pitch / 2.0)
        if all(abs(s - round(s)) < 1e-6 for s in sizes):
            return pitch
    raise ValueError('square and marker sizes need a common pitch of 1/k mm (k <= 100)')


def board_image(spec, margin_m=0.005):
    """Exact board image and its pixel pitch (m): every edge falls on a pixel boundary."""
    pitch = _pitch_m(spec)
    square_px = int(round(spec.square_m / pitch))
    margin_px = int(round(margin_m / pitch))
    size = (spec.squares_x * square_px + 2 * margin_px, spec.squares_y * square_px + 2 * margin_px)
    marker_border = 1
    image = spec.board().generateImage(size, marginSize=margin_px, borderBits=marker_border)
    return image, pitch


def _black_rects(image):
    """Merge black pixels into rectangles ``(x, y, w, h)`` (row runs, extended downwards)."""
    rects, open_runs = [], {}
    for y, row in enumerate(np.vstack((image < 128, np.zeros((1, image.shape[1]), bool)))):
        padded = np.concatenate(([False], row, [False]))
        edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
        runs = set(zip(edges[::2], edges[1::2]))
        for run in list(open_runs):
            if run not in runs:
                y0 = open_runs.pop(run)
                rects.append((run[0], y0, run[1] - run[0], y - y0))
        for run in runs:
            open_runs.setdefault(run, y)
    return rects


def board_svg(spec, margin_m=0.005):
    """Printable SVG in millimetres, with a 100 mm scale bar to check the print scale."""
    image, pitch = board_image(spec, margin_m)
    mm = pitch * 1e3
    h_px, w_px = image.shape
    width_mm, board_h_mm = w_px * mm, h_px * mm
    page_w, page_h = max(width_mm, 110.0) + 10.0, board_h_mm + 30.0
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{page_w:.3f}mm" height="{page_h:.3f}mm" '
           f'viewBox="0 0 {page_w:.3f} {page_h:.3f}" shape-rendering="crispEdges">',
           f'<rect x="0" y="0" width="{page_w:.3f}" height="{page_h:.3f}" fill="white"/>',
           '<g transform="translate(5,5)">']
    for x, y, w, h in _black_rects(image):
        out.append(f'<rect x="{x * mm:.4f}" y="{y * mm:.4f}" width="{w * mm:.4f}" '
                   f'height="{h * mm:.4f}" fill="black"/>')
    out.append('</g>')
    y_bar = 5.0 + board_h_mm + 8.0
    out.append(f'<rect x="5" y="{y_bar:.3f}" width="100" height="0.5" fill="black"/>')
    for i in range(11):
        out.append(f'<rect x="{5 + 10 * i - 0.15:.3f}" y="{y_bar - 2:.3f}" width="0.3" '
                   f'height="{2.5 if i % 5 else 4:.1f}" fill="black"/>')
    label = (f'ChArUco {spec.squares_x}x{spec.squares_y}, square {spec.square_m * 1e3:g} mm, '
             f'marker {spec.marker_m * 1e3:g} mm, DICT_{spec.dictionary}, IDs from {spec.first_id}, '
             f'legacy={spec.legacy_pattern}. Print at 100 %; scale bar = 100 mm.')
    out.append(f'<text x="5" y="{y_bar + 8:.3f}" font-family="sans-serif" font-size="3">{label}</text>')
    out.append('</svg>')
    return '\n'.join(out) + '\n'
