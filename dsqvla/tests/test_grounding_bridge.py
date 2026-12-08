from dataclasses import replace

import numpy as np
import pytest

from dsqvla.grounding import BoxResponse, FixedBoxSource, GroundingBridge
from dsqvla.inference import check_bboxes
from dsqvla.decomposition.scene_records import ObservationRef, Validity


class DelayedBoxSource:
    def __init__(self):
        self.requests = []
        self.response = None

    def submit(self, request, color):
        self.requests.append(request)

    def poll(self):
        response, self.response = self.response, None
        return response

    def respond(self, **overrides):
        request = self.requests[-1]
        self.response = replace(BoxResponse(request.request_id, request.prompt_version,
                                            request.observation.observation_id, (1, 2, 8, 9)),
                                **overrides)


def setup():
    logged = []
    return GroundingBridge(check_bboxes, logged.append, min_box_px=3), logged


def frame(bridge, index, now=None):
    ref = ObservationRef(index, 100 + index, 10 * index, 10.0 + index / 10, 1000.0,
                         'test', 'live', None, 'calibration')
    return bridge.begin_frame(ref, np.zeros((10, 12, 3), dtype=np.uint8),
                              ref.host_monotonic_s if now is None else now)


@pytest.mark.parametrize('bad_box', [
    (1, np.nan, 8, 8), (1, 1, np.inf, 8), (-0.1, 1, 8, 8), (1, 1, 13, 8),
    (1, 1, 3, 8), (1, 1, 8),
])
def test_rejects_bad_boxes_before_perception(bad_box):
    bridge, logged = setup()
    bridge.set_source(FixedBoxSource(bad_box), 'task', 'action')
    assert frame(bridge, 0) is None
    record = bridge.current_record(10.0)
    assert record.validity == Validity.INVALIDATED and record.box_xyxy_px is None
    assert 'Invalid box' in record.reason and logged == [record.reason]


def test_box_validation_uses_existing_coordinate_normalization():
    bridge, _ = setup()
    bridge.set_source(FixedBoxSource((12, 10, 4, 3)), 'task', 'action')
    assert frame(bridge, 0) == (4, 3, 12, 10)


def test_invalidation_waits_for_pending_response_without_second_in_flight():
    bridge, logged = setup()
    old, new = DelayedBoxSource(), DelayedBoxSource()
    bridge.set_source(old, 'task', 'action')
    assert frame(bridge, 0) is None
    bridge.set_source(new, 'task', 'new-action')
    assert bridge.current_record(10.0).validity == Validity.INVALIDATED
    assert frame(bridge, 1) is None
    assert len(old.requests) == 1 and not new.requests
    old.respond()
    assert frame(bridge, 2) is None
    rejected = bridge.current_record(10.2)
    assert rejected.validity == Validity.LATE_RESPONSE
    assert rejected.request_id == old.requests[0].request_id
    assert rejected.action_id == 'action' and not len(rejected.primitives)
    assert logged[0].startswith('LATE_RESPONSE')
    assert frame(bridge, 3) is None and len(new.requests) == 1
    new.respond()
    assert frame(bridge, 4) == (1, 2, 8, 9)


@pytest.mark.parametrize('overrides, now', [
    ({'prompt_version': 42}, 10.1),
    ({'observation_id': 42}, 10.1),
    ({}, 11.00001),
])
def test_rejects_mismatched_metadata_or_expired_response(overrides, now):
    bridge, _ = setup()
    source = DelayedBoxSource()
    bridge.set_source(source, 'task', 'action')
    assert frame(bridge, 0) is None
    source.respond(**overrides)
    assert frame(bridge, 1, now=now) is None
    assert bridge.current_record(now).validity == Validity.LATE_RESPONSE


def test_foreign_request_id_does_not_consume_pending_request():
    bridge, _ = setup()
    source = DelayedBoxSource()
    bridge.set_source(source, 'task', 'action')
    assert frame(bridge, 0) is None
    source.respond(request_id='not-the-pending-request')
    assert frame(bridge, 1) is None
    assert bridge.current_record(10.1).validity == Validity.LATE_RESPONSE
    source.respond()
    assert frame(bridge, 2) == (1, 2, 8, 9)
    assert len(source.requests) == 1
