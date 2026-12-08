"""CPU tests for scripts/eval_segmentation.py and the retired front-ends it still reports."""
from pathlib import Path

import numpy as np
import pytest
import torch

import eval_segmentation as ev
from dsqvla.inference_utils.utils import load_config
from retired_frontends.geometric import label_blobs, snap_to_colour

REPO_ROOT = Path(__file__).resolve().parents[2]
TABLE_DEPTH = 0.8
OBJECT_HEIGHT = 0.1
BOX = (slice(40, 90), slice(50, 110))  # rows, cols of the synthetic object


@pytest.fixture
def table_scene():
    """A camera looking straight down at a table, with one 10 cm tall box on it."""
    height, width = 120, 160
    k = np.array([[200.0, 0, width / 2], [0, 200.0, height / 2], [0, 0, 1]])
    depth = np.full((height, width), TABLE_DEPTH, np.float32)
    depth[BOX] = TABLE_DEPTH - OBJECT_HEIGHT
    bgr = np.full((height, width, 3), 90, np.uint8)
    bgr[BOX] = 230
    gt = np.zeros((height, width), np.int32)
    gt[BOX] = 7
    return dict(bgr=bgr, depth=depth, rays=ev.make_rays(k, width, height), gt=gt,
                gt_plane=(np.array([0.0, 0.0, -1.0]), TABLE_DEPTH))


def test_label_blobs_drops_components_below_the_area_threshold():
    mask = np.zeros((40, 40), np.uint8)
    mask[2:12, 2:12] = 255      # 100 px, kept
    mask[30:33, 30:33] = 255    # 9 px, dropped

    cleaned, labels = label_blobs(50, mask)

    assert cleaned[5, 5] == 255 and cleaned[31, 31] == 0
    assert set(np.unique(labels)) == {0, 1}


def test_snap_to_colour_with_zero_radius_returns_the_mask_unchanged():
    mask = (np.random.default_rng(0).random((20, 20)) > 0.5).astype(np.uint8) * 255
    assert snap_to_colour(mask, np.zeros((20, 20, 3), np.uint8), 0, 1e-2) is mask


@pytest.mark.parametrize('margin', [0, 2])
def test_snap_to_colour_puts_the_mask_on_the_colour_edge(margin):
    colour = np.zeros((60, 60, 3), np.uint8)
    colour[20:40, 20:40] = 255
    on_edge = np.zeros((60, 60), np.uint8)
    on_edge[20:40, 20:40] = 255
    mask = np.zeros((60, 60), np.uint8)
    mask[20 - margin:40 + margin, 20 - margin:40 + margin] = 255  # depth bleeding past the object

    snapped = snap_to_colour(mask, colour, 8, 1e-2)

    np.testing.assert_array_equal(snapped, on_edge)


def test_identical_prediction_scores_perfectly(table_scene):
    gt = table_scene['gt']

    foreground = ev.foreground_metrics(gt > 0, gt > 0, tol=2)
    instances, matches = ev.instance_metrics(gt, gt, tol=2)

    assert foreground['fg_iou'] == 1.0 and foreground['fg_mae'] == 0.0
    assert instances['inst_overlap_f'] == 1.0 and instances['inst_f075'] == 1.0
    assert instances['inst_under_seg'] == 0 and matches == [(7, 7)]


def test_empty_prediction_scores_zero_overlap(table_scene):
    gt = table_scene['gt']
    foreground = ev.foreground_metrics(np.zeros_like(gt, bool), gt > 0, tol=2)
    assert foreground['fg_iou'] == 0.0


def test_geometric_segmenter_finds_the_object_and_the_table(table_scene):
    segmenter = ev.GeometricSegmenter()

    result = segmenter(table_scene)

    ids = np.unique(result['labels'][BOX])
    assert len(ids) == 1 and ids[0] > 0
    assert (result['labels'][:20] == 0).all()
    plane = ev.plane_metrics(result['plane'], table_scene['gt_plane'])
    assert plane['plane_angle_deg'] < 0.5 and plane['plane_offset_mm'] < 1.0


def test_fastsam_segmenter_runs_the_live_step_with_the_live_settings(table_scene, monkeypatch,
                                                                     tmp_path):
    config = load_config()
    seg = config.segmentation
    calls = []
    object_mask = np.zeros((1, *table_scene['depth'].shape), bool)
    object_mask[0][BOX] = True

    def fake_segment(model, images, tables, texts, predict_args, *filters, **kwargs):
        calls.append(dict(texts=texts, predict_args=predict_args, filters=filters, kwargs=kwargs))
        return [object_mask]

    monkeypatch.setattr(ev, 'load_fastsam', lambda weights, device: ('model', device))
    monkeypatch.setattr(ev, 'segment_on_table', fake_segment)
    weights = tmp_path / 'FastSAM-test.pt'
    weights.touch()

    result = ev.FastSAMSegmenter(str(weights), 'cpu', config)(table_scene)

    assert calls == [dict(texts=None, kwargs={},
                          predict_args=dict(device='cpu', conf=seg.conf, iou=seg.iou,
                                            imgsz=seg.img_size),
                          filters=(seg.max_mask_ratio, seg.min_blob_area, seg.min_above_ratio))]
    # Only the raised part of the mask survives, as in the live clean_labels step.
    assert (result['labels'][BOX] == 1).mean() > 0.9 and (result['labels'][:20] == 0).all()


@pytest.mark.parametrize('variant, weights', [('u2net', 'runs/u2net/v2/best.pth'),
                                              ('u2netp', 'runs/u2netp/v1/best.pth')])
def test_restored_u2net_matches_the_trained_weights(variant, weights):
    path = REPO_ROOT / weights
    if not path.is_file():
        pytest.skip(f'no weights at {weights}')
    from retired_frontends.u2net import U2Net, U2NetP

    model = U2Net() if variant == 'u2net' else U2NetP()
    checkpoint = torch.load(path, map_location='cpu')

    model.load_state_dict(checkpoint.get('model', checkpoint))  # strict: every key must match


def test_oracle_returns_the_ground_truth(table_scene):
    result = ev.OracleSegmenter()(table_scene)
    assert result['labels'] is table_scene['gt'] and result['plane'] is table_scene['gt_plane']
