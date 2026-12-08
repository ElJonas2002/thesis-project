import json
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np
import pytest

from dsqvla.grounding import GroundingBridge
from dsqvla.inference import check_bboxes
from dsqvla.inference_utils.utils import parse_command
from dsqvla.decomposition.scene_records import ObservationRef, Validity
from dsqvla.planner.dsqvla_planner import TaskSession, VLMBoxSource, VLMPlanner, parse_answer

IMAGE = np.zeros((480, 640, 3), np.uint8)


def planner_replying(*replies):
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        reply = replies[len(sent) - 1]
        return httpx.Response(200, json={'choices': [{'message': {'content': reply}}]})

    client = httpx.Client(base_url='http://vlm/v1', transport=httpx.MockTransport(handler))
    return VLMPlanner('http://vlm/v1', 'model', client=client, log=lambda _: None), sent


def test_locate_converts_norm1000_boxes_to_image_pixels():
    planner, sent = planner_replying(
        '```json\n[{"bbox_2d": [100, 250, 500, 750], "label": "mug"}]\n```')
    assert planner.locate('white mug', IMAGE) == [(64, 120, 320, 360)]
    content = sent[0]['messages'][1]['content']
    assert content[1]['image_url']['url'].startswith('data:image/png;base64,')
    assert sent[0]['temperature'] == 0


def test_decompose_and_completion_answers():
    planner, _ = planner_replying(
        '[{"step": "Pick up the red cube", "target": "red cube"}, {"step": "bad"}]',
        'The cube is in the bowl.\nAnswer: True', 'Answer: Unknown')
    steps = planner.decompose('put the red cube in the bowl', IMAGE)
    assert [(s.instruction, s.target) for s in steps] == [('Pick up the red cube', 'red cube')]
    assert planner.is_done('Pick up the red cube', IMAGE, IMAGE) is True
    assert planner.is_done('Pick up the red cube', IMAGE, IMAGE) is None
    assert parse_answer('Answer: False') is False


class FakePlanner:
    def __init__(self, boxes):
        self.boxes = boxes

    def locate(self, target, image):
        return self.boxes


def ground(boxes):
    logged = []
    bridge = GroundingBridge(check_bboxes, logged.append, min_box_px=3, max_response_age_s=10.0)
    pool = ThreadPoolExecutor(1)
    bridge.set_source(VLMBoxSource(FakePlanner(boxes), 'red cube', pool), 'task', 'step-1')
    color = np.zeros((10, 12, 3), np.uint8)
    for index in range(2):
        # The second frame arrives 3 s after the first: a slow VLM reply must still be accepted.
        ref = ObservationRef(index, index, 0.0, 10.0 + 3 * index, 0.0, 'run', 'live', None, 'cal')
        if index == 1:
            pool.shutdown(wait=True)
        box = bridge.begin_frame(ref, color, ref.host_monotonic_s)
    return box, bridge.current_record(13.0), logged


def test_vlm_box_reaches_the_bridge_after_a_slow_reply():
    box, _, _ = ground([(1, 2, 8, 9)])
    assert box == (1, 2, 8, 9)


@pytest.mark.parametrize('boxes, message',
                         [([], 'no "red cube"'), ([(1, 1, 5, 5)] * 2, '2 matches')])
def test_no_or_several_vlm_matches_are_reported_without_a_box(boxes, message):
    box, record, logged = ground(boxes)
    assert box is None
    assert record.validity == Validity.INVALIDATED and message in record.reason
    assert any(message in line for line in logged)


def test_task_session_walks_through_steps():
    planner, _ = planner_replying(
        '[{"step": "Pick up the red cube", "target": "red cube"},'
        ' {"step": "Place it in the bowl", "target": "bowl"}]',
        'Answer: True')
    session = TaskSession(planner, 'put the red cube in the bowl', IMAGE, lambda _: None)
    session.pool.submit(lambda: None).result()
    event = session.poll(IMAGE)
    assert event[0] == 'step' and event[2].target == 'red cube'
    session.check(IMAGE)
    session.pool.submit(lambda: None).result()
    assert session.poll(IMAGE)[2].target == 'bowl'
    assert session.advance(IMAGE) == ('done',)
    session.close()


def test_check_verdict_for_a_previous_step_is_ignored():
    planner, _ = planner_replying(
        '[{"step": "Pick up the red cube", "target": "red cube"},'
        ' {"step": "Place it in the bowl", "target": "bowl"}]',
        'Answer: True')
    session = TaskSession(planner, 'put the red cube in the bowl', IMAGE, lambda _: None)
    session.pool.submit(lambda: None).result()
    session.poll(IMAGE)
    session.check(IMAGE)
    assert session.advance(IMAGE)[2].target == 'bowl'  # forced to the next step meanwhile
    session.pool.submit(lambda: None).result()
    assert session.poll(IMAGE) is None
    assert session.step.target == 'bowl'
    session.close()


def test_task_commands_parse():
    assert parse_command('v put the cube in the bowl') == ('task', 'put the cube in the bowl')
    assert [parse_command(k) for k in 'nfr'] == [('check',), ('next',), ('retry',)]
    with pytest.raises(ValueError):
        parse_command('v')


def test_planner_rejects_unknown_settings():
    with pytest.raises(TypeError, match='bbox_fromat'):
        VLMPlanner('http://vlm/v1', 'model', bbox_fromat='norm1000')
