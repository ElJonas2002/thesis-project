"""Synthetic surface and occupancy metric regressions; no ROS or datasets required."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from intel_realsense import deformable_sq as dsq
from intel_realsense import superflex_utils as metrics


SURFACE_KEYS = (
    "chamfer_l1_mm", "chamfer_l2_mm2", "chamfer_l1_normalized",
    "chamfer_l2_normalized", "f_score_1pct", "precision_1pct", "recall_1pct",
)
DISTANCE_KEYS = SURFACE_KEYS[:4] + ("radial_mm", "cover_mm", "cover_p95_mm")


def sphere(count=1):
    """Unbatched unit spheres in metres, already filtered to active primitives."""
    return {
        "scale": torch.ones(count, 3, dtype=torch.float64),
        "shape": torch.ones(count, 2, dtype=torch.float64),
        "rotate": torch.eye(3, dtype=torch.float64).repeat(count, 1, 1),
        "trans": torch.zeros(count, 3, dtype=torch.float64),
    }


def quality(params, reference, **kwargs):
    return metrics.evaluate_quality(
        params, reference, normalization_scale=1.0,
        samples=128, resolution=16, seed=17, **kwargs,
    )


@pytest.mark.parametrize("as_tensor", [False, True])
def test_translation_has_analytical_unsquared_and_squared_units(as_tensor):
    reference = np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]])
    surface = reference + [0., 0., 0.005]
    if as_tensor:
        reference, surface = torch.from_numpy(reference), torch.from_numpy(surface)
    result = metrics.surface_quality_metrics(reference, surface, 0.5)
    expected = dict(zip(SURFACE_KEYS, [5., 25., 0.01, 0.0001, 1., 1., 1.]))
    for key, value in expected.items():
        assert result[key] == pytest.approx(value, rel=1e-6, abs=1e-12)


def test_asymmetric_counts_average_directions_not_pooled_points():
    reference = np.array([[0., 0., 0.], [0.004, 0., 0.], [0.020, 0., 0.]])
    surface = np.array([[0., 0., 0.], [0.030, 0., 0.]])
    result = metrics.surface_quality_metrics(reference, surface, 0.5)
    l1 = 0.5 * (0.014 / 3 + 0.010 / 2)
    l2 = 0.5 * ((0.004 ** 2 + 0.010 ** 2) / 3 + 0.010 ** 2 / 2)
    assert result["chamfer_l1_mm"] == pytest.approx(l1 * 1000)
    assert result["chamfer_l2_mm2"] == pytest.approx(l2 * 1e6)
    assert result["chamfer_l1_normalized"] == pytest.approx(l1 / 0.5)
    assert result["chamfer_l2_normalized"] == pytest.approx(l2 / 0.5 ** 2)
    assert result["precision_1pct"] == pytest.approx(1 / 2)
    assert result["recall_1pct"] == pytest.approx(2 / 3)
    assert result["f_score_1pct"] == pytest.approx(4 / 7)


@pytest.mark.parametrize("distance, expected", [(1., 1.), (1.0001, 0.)])
def test_f_score_threshold_is_inclusive(distance, expected):
    result = metrics.surface_quality_metrics(
        np.zeros((1, 3)), np.array([[distance, 0., 0.]]), 100.,
    )
    for key in SURFACE_KEYS[4:]:
        assert result[key] == expected


def test_normalization_is_invariant_under_joint_rescaling():
    reference = np.array([[0., 0., 0.], [0.03, 0., 0.]])
    surface = np.array([[0.002, 0., 0.], [0.03, 0.02, 0.]])
    original = metrics.surface_quality_metrics(reference, surface, 0.5)
    factor = 7.
    scaled = metrics.surface_quality_metrics(reference * factor, surface * factor, 3.5)
    for key in SURFACE_KEYS[2:]:
        assert scaled[key] == pytest.approx(original[key], abs=1e-12)
    assert scaled["chamfer_l1_mm"] == pytest.approx(original["chamfer_l1_mm"] * factor)
    assert scaled["chamfer_l2_mm2"] == pytest.approx(
        original["chamfer_l2_mm2"] * factor ** 2,
    )


@pytest.mark.parametrize("scale", [0., -1., np.nan, np.inf, -np.inf])
def test_surface_rejects_invalid_normalization_scale(scale):
    with pytest.raises(ValueError):
        metrics.surface_quality_metrics(np.zeros((1, 3)), np.zeros((1, 3)), scale)


@pytest.mark.parametrize("bad", [
    np.empty((0, 3)), np.zeros((3,)), np.zeros((2, 2)), np.zeros((1, 2, 3)),
    np.array([[np.nan, 0., 0.]]), np.array([[0., np.inf, 0.]]),
])
@pytest.mark.parametrize("side", ["reference", "surface"])
def test_surface_rejects_invalid_clouds(bad, side):
    args = {"reference": np.zeros((1, 3)), "surface": np.zeros((1, 3))}
    args[side] = bad
    with pytest.raises(ValueError):
        metrics.surface_quality_metrics(**args, normalization_scale=1.)


@pytest.mark.parametrize("chunk_size", [1, 2, 4096])
@pytest.mark.parametrize("labels_dtype", [torch.bool, torch.int64, torch.float64])
def test_occupancy_is_union_iou_not_primitive_average(chunk_size, labels_dtype):
    params = sphere(2)
    params["trans"][1, 0] = 3.
    points = torch.tensor([[0.2, 0., 0.], [3.2, 0., 0.], [6., 0., 0.],
                           [7., 0., 0.]], dtype=torch.float64)
    labels = torch.tensor([1, 0, 1, 0], dtype=labels_dtype)
    assert metrics.occupancy_iou(params, points, labels, chunk_size) == pytest.approx(1 / 3)


def test_tapering_changes_occupancy():
    rigid = sphere()
    deformed = {**rigid, "tapering": torch.tensor([[0.6, 0.]], dtype=torch.float64)}
    points = torch.tensor([[0.2, 0., 0.], [0.95, 0., 0.5], [2., 0., 0.]],
                          dtype=torch.float64)
    labels = torch.tensor([True, True, False])
    assert metrics.occupancy_iou(rigid, points, labels) == pytest.approx(0.5)
    assert metrics.occupancy_iou(deformed, points, labels) == pytest.approx(1.)


def test_empty_occupancy_prediction_and_empty_union_are_distinct():
    points = torch.tensor([[0.2, 0., 0.], [2., 0., 0.]], dtype=torch.float64)
    assert metrics.occupancy_iou(sphere(0), points, torch.tensor([True, False])) == 0.
    with pytest.raises(ValueError):
        metrics.occupancy_iou(sphere(0), points, torch.tensor([False, False]))
    # Empty GT alone is valid when prediction makes the union nonempty.
    assert metrics.occupancy_iou(sphere(), points, torch.tensor([False, False])) == 0.


@pytest.mark.parametrize("points, labels", [
    (torch.zeros(2, 2), torch.zeros(2)),
    (torch.zeros(1, 2, 3), torch.zeros(2)),
    (torch.tensor([[float("nan"), 0., 0.]]), torch.ones(1)),
    (torch.tensor([[0., float("inf"), 0.]]), torch.ones(1)),
    (torch.zeros(2, 3), torch.ones(3)),
    (torch.zeros(2, 3), torch.ones(2, 1)),
    (torch.zeros(2, 3), torch.tensor([0., 0.5])),
    (torch.zeros(2, 3), torch.tensor([0, 2])),
    (torch.zeros(2, 3), torch.tensor([0, -1])),
    (torch.zeros(2, 3), torch.tensor([0., float("nan")])),
])
def test_occupancy_rejects_invalid_points_and_labels(points, labels):
    with pytest.raises(ValueError):
        metrics.occupancy_iou(sphere(), points, labels)


@pytest.mark.parametrize("numpy_params", [False, True])
def test_quality_reports_missing_gt_as_unavailable_not_zero(numpy_params):
    params = sphere()
    if numpy_params:
        params = {key: value.numpy() for key, value in params.items()}
    result = quality(params, np.array([[1., 0., 0.], [0., 1., 0.]]))
    assert result["iou"] is None
    assert result["iou_status"] == "unavailable_no_occupancy_gt"
    assert result["reference_kind"] == "visible_surface"
    assert result["status"] == "ok"
    assert result["n_sq"] == 1
    for key in SURFACE_KEYS + ("radial_mm", "cover_mm", "cover_p95_mm"):
        assert np.isfinite(result[key])
    assert result["radial_mm"] == pytest.approx(0., abs=1e-9)


def test_quality_preserves_full_surface_provenance_and_real_iou():
    points = torch.tensor([[0.2, 0., 0.], [2., 0., 0.]], dtype=torch.float64)
    result = quality(sphere(), np.array([[1., 0., 0.]]), reference_kind="full_surface",
                     points_iou=points, occ_gt=torch.tensor([True, False]))
    assert result["reference_kind"] == "full_surface"
    assert result["iou_status"] == "ok"
    assert result["iou"] == pytest.approx(1.)


@pytest.mark.parametrize("missing", ["points_iou", "occ_gt"])
@pytest.mark.parametrize("empty", [False, True])
def test_quality_rejects_partial_iou_gt_even_for_empty_prediction(missing, empty):
    inputs = {"points_iou": torch.zeros(1, 3), "occ_gt": torch.ones(1, dtype=torch.bool)}
    inputs.pop(missing)
    with pytest.raises(ValueError):
        quality(sphere(0 if empty else 1), np.array([[1., 0., 0.]]), **inputs)


@pytest.mark.parametrize("deformation", ["tapering", "bending"])
def test_quality_samples_deformed_surface_reproducibly(monkeypatch, deformation):
    params = sphere()
    if deformation == "tapering":
        params["tapering"] = torch.tensor([[0.6, -0.3]], dtype=torch.float64)
    else:
        params["bending_k"] = torch.tensor([[0.5, 0., 0.]], dtype=torch.float64)
        params["bending_a"] = torch.zeros(1, 3, dtype=torch.float64)
    sample_surface = dsq.sample_surface
    reference, _ = sample_surface(params, 128, resolution=16,
                                  generator=torch.Generator().manual_seed(17))
    captured = []

    def capture(*args, **kwargs):
        generator = kwargs.get("generator")
        assert generator is not None
        assert generator.device.type == "cpu"
        sampled = sample_surface(*args, **kwargs)
        captured.append(sampled[0].clone())
        return sampled

    monkeypatch.setattr(dsq, "sample_surface", capture)
    first = quality(params, reference)
    # Global RNG must not influence the explicit local seed or escape this test.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(991)
        second = quality(params, reference)
    assert len(captured) == 2
    assert torch.equal(captured[0], captured[1])
    torch.testing.assert_close(captured[0].double(), reference, rtol=0, atol=1e-6)
    for key in SURFACE_KEYS:
        assert first[key] == second[key]
    assert first["chamfer_l1_mm"] == pytest.approx(0., abs=1e-3)
    assert first["chamfer_l2_mm2"] == pytest.approx(0., abs=1e-6)
    assert first["f_score_1pct"] == 1.
    rigid = quality(sphere(), reference)
    assert rigid["chamfer_l1_mm"] > 1.


def test_empty_prediction_warns_and_has_no_fictitious_distances():
    with pytest.warns(UserWarning):
        result = quality(sphere(0), np.array([[1., 0., 0.]]))
    assert result["status"] == "empty_prediction"
    assert result["n_sq"] == 0
    assert result["iou"] is None
    assert result["iou_status"] == "unavailable_no_occupancy_gt"
    assert result["reference_kind"] == "visible_surface"
    for key in DISTANCE_KEYS:
        assert result[key] is None
    for key in SURFACE_KEYS[4:]:
        assert result[key] == 0.


def test_empty_prediction_with_gt_has_zero_iou_not_unavailable():
    with pytest.warns(UserWarning):
        result = quality(sphere(0), np.array([[1., 0., 0.]]),
                         points_iou=torch.zeros(1, 3), occ_gt=torch.tensor([True]))
    assert result["iou"] == 0.
    assert result["iou_status"] == "ok"


@pytest.fixture
def evaluator():
    pytest.importorskip('sensor_msgs.msg', reason='evaluator imports ROS message helpers')
    path = Path(__file__).resolve().parents[3] / 'scripts' / 'eval_segmentation.py'
    spec = importlib.util.spec_from_file_location('eval_segmentation_metrics_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_evaluator_radial_error_includes_deformations(evaluator):
    params = sphere()
    params['tapering'] = torch.tensor([[0.6, -0.3]], dtype=torch.float64)
    points = dsq.surface_grid(params, 8).reshape(-1, 3).numpy()
    primitives = {key: value.numpy() for key, value in params.items()}
    assert evaluator.radial_error(points, primitives) < 1e-8
    del primitives['tapering']
    assert evaluator.radial_error(points, primitives) > 1.


@pytest.mark.parametrize('backend, prefix', [('superflex', 'sf'), ('superdec', 'sd')])
def test_evaluator_reports_real_surface_metrics_and_core_columns(evaluator, backend, prefix):
    params = {key: value.numpy() for key, value in sphere().items()}
    reference = dsq.surface_grid(sphere(), 8).reshape(-1, 3).numpy()

    def runner(clouds, plane):
        assert len(clouds) == 1
        return [params]

    result = evaluator.superdec_metrics(runner, [(reference, reference)], None,
                                        torch.device('cpu'), backend, samples=128, resolution=16)
    for key in ('chamfer_l1_mm', 'chamfer_l2_mm2', 'f_score_1pct', 'n_sq'):
        assert np.isfinite(result[f'{prefix}_{key}'])
        assert f'{prefix}_{key}' in evaluator.CORE_METRICS
    assert np.isnan(result[f'{prefix}_iou'])
    assert result[f'{prefix}_empty_predictions'] == 0
    assert result[f'{prefix}_runtime_per_object_ms'] == result[f'{prefix}_latency_ms']


@pytest.mark.parametrize('flag, backend', [
    ('--superflex', 'superflex'), ('--superdec', 'superdec'),
])
def test_evaluator_cli_selects_checkpoint_and_preserves_csv_provenance(
        evaluator, monkeypatch, tmp_path, flag, backend):
    import sys
    import pandas as pd
    from intel_realsense import superdec_utils

    calls = []

    def make_runner(selected, **kwargs):
        calls.append((selected, kwargs))
        return object()

    def evaluate_model(name, args, device, runner):
        assert args.superdec_every == 1
        assert args.sq_backend == backend
        prefix = 'sf' if backend == 'superflex' else 'sd'
        row = dict(model=name, scene=90, view=0, latency_ms=1.,
                   sq_backend=backend, sq_reference='visible_surface',
                   **{f'{prefix}_chamfer_l1_mm': 2., f'{prefix}_iou': np.nan})
        info = dict(model=name, sq_backend=backend, sq_checkpoint=args.checkpoint_dir,
                    sq_reference='visible_surface', sq_iou_status='unavailable_no_occupancy_gt')
        return [row], info

    monkeypatch.setattr(superdec_utils, 'make_runner', make_runner)
    monkeypatch.setattr(evaluator, 'evaluate_model', evaluate_model)
    monkeypatch.setattr(sys, 'argv', [
        'eval_segmentation.py', '--models', 'oracle', flag,
        '--superdec-every', '1', '--out', str(tmp_path),
    ])
    evaluator.main()
    assert calls[0][0] == backend
    assert calls[0][1]['checkpoint_dir'].endswith(superdec_utils.DEFAULT_CHECKPOINTS[backend])
    for filename in ('segmentation_summary.csv', 'segmentation_summary_core.csv'):
        table = pd.read_csv(tmp_path / filename)
        assert table.loc[0, 'sq_backend'] == backend
        assert table.loc[0, 'sq_reference'] == 'visible_surface'
        assert table.loc[0, 'sq_iou_status'] == 'unavailable_no_occupancy_gt'


def test_quality_rejects_degenerate_auto_normalization():
    with pytest.raises(ValueError, match='normalization_scale'):
        metrics.evaluate_quality(sphere(), np.zeros((2, 3)))


def test_offline_deformation_statistics_accept_empty_predictions():
    path = Path(__file__).resolve().parents[3] / 'scripts' / 'superdec_offline.py'
    spec = importlib.util.spec_from_file_location('offline_metrics_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out = {'tapering': torch.empty(1, 0, 2), 'bending_k': torch.empty(1, 0, 3)}
    assert module.deformation_extremes(out, 0, np.zeros(0, dtype=bool)) == (None, None)
