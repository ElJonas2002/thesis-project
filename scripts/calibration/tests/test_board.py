"""Boards: printable SVG, IDs, and detection on rendered images."""
from dataclasses import replace
import re

import numpy as np
import pytest

from handeye import board as hb, geometry as g, synthetic as s

K, SIZE = s.K_D435, s.SIZE_D435


def svg_to_image(svg, pitch_mm, shape):
    """Rasterise the black rectangles of ``board_svg`` back onto the board pixel grid."""
    img = np.full(shape, 255, np.uint8)
    body = svg.split('<g transform="translate(5,5)">')[1].split('</g>')[0]
    for x, y, w, h in re.findall(r'x="([\d.]+)" y="([\d.]+)" width="([\d.]+)" height="([\d.]+)"', body):
        c = [int(round(float(v) / pitch_mm)) for v in (x, y, w, h)]
        img[c[1]:c[1] + c[3], c[0]:c[0] + c[2]] = 0
    return img


@pytest.mark.parametrize('spec', [hb.FLANGE_BOARD, hb.TABLE_BOARD])
def test_svg_reproduces_board_exactly(spec):
    image, pitch = hb.board_image(spec)
    svg = hb.board_svg(spec)
    assert np.array_equal(svg_to_image(svg, pitch * 1e3, image.shape), (image >= 128) * 255)


def test_svg_has_physical_size():
    spec = hb.FLANGE_BOARD
    image, pitch = hb.board_image(spec, margin_m=0.005)
    w_mm, h_mm = spec.size_m[0] * 1e3 + 10, spec.size_m[1] * 1e3 + 10
    assert image.shape[1] * pitch * 1e3 == pytest.approx(w_mm)
    assert image.shape[0] * pitch * 1e3 == pytest.approx(h_mm)


def test_pitch_must_exist():
    with pytest.raises(ValueError):
        hb.board_image(replace(hb.FLANGE_BOARD, square_m=0.0221, marker_m=0.01603))


def test_flange_and_table_ids_do_not_clash():
    flange = set(hb.FLANGE_BOARD.board().getIds().ravel())
    table = set(hb.TABLE_BOARD.board().getIds().ravel())
    assert not flange & table


def test_too_many_markers_for_dictionary():
    with pytest.raises(ValueError):
        replace(hb.FLANGE_BOARD, first_id=90).board()


def _view(spec, dist, offset=(0.15, 0.08)):
    """``T_cam_board`` of a camera ``dist`` in front of the printed side, slightly off-axis."""
    eye = spec.centre + np.array([offset[0], offset[1], -dist])
    return g.invert(g.look_at(eye, spec.centre, up=(0, -1, 0)))


@pytest.mark.parametrize('spec, dist, max_mm, max_deg', [
    (hb.FLANGE_BOARD, 0.6, 0.5, 0.2),
    (hb.FLANGE_BOARD, 1.1, 1.5, 0.5),
    (hb.TABLE_BOARD, 0.35, 0.5, 0.1),
    (hb.TABLE_BOARD, 0.6, 0.5, 0.1),
])
def test_pose_from_rendered_image(spec, dist, max_mm, max_deg):
    T = _view(spec, dist)
    obs = hb.detect(s.render(spec, T, K, SIZE), spec)
    assert obs is not None and len(obs.ids) == spec.inner_corners
    pose, reason = hb.board_pose(obs, K, np.zeros(5))
    assert reason is None
    dt, dr = g.difference(pose.T, T)
    assert dt * 1e3 < max_mm and dr < max_deg


def test_table_board_needs_legacy_layout():
    spec = hb.TABLE_BOARD
    T = _view(spec, 0.45)
    img = s.render(spec, T, K, SIZE)
    wrong = replace(spec, legacy_pattern=False)
    pose, _ = hb.board_pose(hb.detect(img, wrong), K, np.zeros(5))
    if pose is not None:
        dt, dr = g.difference(pose.T, T)
        assert dt > 5e-3 or dr > 1.0


def test_other_board_is_not_detected():
    """The flange detector ignores the table board (no shared IDs)."""
    img = s.render(hb.TABLE_BOARD, _view(hb.TABLE_BOARD, 0.45), K, SIZE)
    assert hb.detect(img, hb.FLANGE_BOARD) is None
