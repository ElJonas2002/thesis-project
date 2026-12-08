import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from dsqvla.decomposition.scene_records import (
    ObservationRef, SelectedObjectRecord, Validity, scene_summary,
)
from dsqvla.decomposition.sq_records import SUPERQUADRIC_DTYPE


def record(primitives=None, frame_number=27, timestamp_ms=32.125):
    observation = ObservationRef(4, frame_number, timestamp_ms, 10.0, 1000.0, 'test-run',
                                 'bag', '/replay/test.db3', 'camera-hash')
    if primitives is None:
        primitives = np.zeros(2, SUPERQUADRIC_DTYPE)
        primitives['instance'] = 7
        primitives['x'] = 0.123456
        primitives['bend_a_z'] = 0.234567
    return SelectedObjectRecord('task', 'action', 'task/target-1', 'req-1', 1, observation,
                                (1, 1, 8, 8), int(primitives[0]['instance']), 30, 25,
                                primitives, observation.observation_id, Validity.VALID, '')


def test_record_round_trip_and_schema():
    original = record()
    data = json.loads(json.dumps(original.to_dict(), allow_nan=False))
    decoded = SelectedObjectRecord.from_dict(data)
    assert decoded.to_dict() == data
    np.testing.assert_array_equal(decoded.primitives, original.primitives)
    assert data['instance_label_scope'] == 'frame_local'
    assert data['observation']['source_path'] == '/replay/test.db3'
    with pytest.raises(ValueError, match='schema'):
        SelectedObjectRecord.from_dict(dict(data, schema_version=999))


def test_actionable_only_for_current_matching_fresh_frame():
    original = record()
    now = dict(now_monotonic_s=11.0, prompt_version=1, max_age_s=1.0)
    assert original.is_actionable(**now)
    for candidate, clock in (
        (original, dict(now, now_monotonic_s=np.nextafter(11.0, np.inf))),
        (original, dict(now, now_monotonic_s=9.9)),
        (replace(original, sq_observation_id=3), now),
    ):
        stale = candidate.qualified(**clock)
        assert stale.validity == Validity.STALE
        assert stale.reason and len(stale.primitives) == 0
        assert not candidate.is_actionable(**clock)
    assert original.qualified(**dict(now, prompt_version=2)).validity == Validity.INVALIDATED


def test_summary_is_deterministic_bounded_and_frame_qualified():
    valid = record()
    stale = replace(valid, target_id='task/target-2',
                    observation=replace(valid.observation, observation_id=3),
                    sq_observation_id=3)
    invalid = replace(valid, target_id='task/target-3').withheld(Validity.EMPTY_MASK, 'empty')
    omitted = replace(valid, target_id='task/target-4')
    candidates = [invalid, omitted, stale, valid]
    limits = dict(now_monotonic_s=10.1, prompt_version=1, max_age_s=1.0,
                  max_objects=3, max_primitives_per_object=1)
    summary = scene_summary(valid.observation, candidates, **limits)
    assert scene_summary(valid.observation, reversed(candidates), **limits) == summary
    parsed = json.loads(summary)
    assert list(parsed) == sorted(parsed)
    assert parsed['schema_version'] == 1
    assert parsed['frame'] == 'camera_color_optical'
    assert parsed['units'] == {'length': 'm', 'angle': 'rad', 'curvature': '1/m'}
    winner, older, empty = parsed['objects']
    assert winner['validity'] == 'VALID' and len(winner['primitives']) == 1
    assert winner['primitives'][0]['x'] == 0.123
    assert winner['primitives'][0]['bend_a_z'] == 0.235
    assert older['validity'] == 'STALE' and older['primitives'] == []
    assert empty['validity'] == 'EMPTY_MASK' and empty['primitives'] == []


def test_recorded_primitives_and_plane_load_without_conversion():
    repo = Path(__file__).resolve().parents[2]
    fixture = Path(os.environ.get(
        'DSQVLA_RECORDED_FIXTURE', repo / 'logs/dsqvla/20261125_110239/frame_000006'))
    if not fixture.exists():
        pytest.skip(f'recorded frame {fixture} is not available (logs/ is not versioned)')
    with np.load(fixture / 'superquadrics.npz', allow_pickle=False) as data, \
            np.load(fixture / 'plane.npz', allow_pickle=False) as plane:
        rows = data['records']
        assert rows.dtype == SUPERQUADRIC_DTYPE and len(rows)
        assert plane['normal'].shape == (3,) and np.isfinite(plane['offset']).all()
        for label in np.unique(rows['instance']):
            expected = rows[rows['instance'] == label]
            selected = record(expected, data['frame_number'].item(), data['timestamp_ms'].item())
            recovered = SelectedObjectRecord.from_dict(json.loads(json.dumps(selected.to_dict())))
            np.testing.assert_array_equal(recovered.primitives, expected)
            assert recovered.observation.frame_number == data['frame_number'].item()
            assert recovered.observation.timestamp_ms == data['timestamp_ms'].item()
