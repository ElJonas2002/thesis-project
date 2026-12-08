"""
Replay of the recorded Dec 2 VLM session (`logs/dsqvla/20261202_163252/run.log`) through the
task loop of `SQDecompositionSystem`, against a stub OpenAI-compatible server that returns the
recorded replies in order. No GPU, camera or real VLM is used.

Set DSQVLA_REPLAY_TRANSCRIPT=<file> to also write the replayed transcript, e.g. to compare two
code versions.
"""
import ast
import json
import os
import re
from functools import partial
from pathlib import Path

import httpx
import numpy as np
import pytest

from dsqvla import inference
from dsqvla.decomposition.scene_records import ObservationRef
from dsqvla.planner.dsqvla_planner import VLMPlanner

RUN_LOG = Path(os.environ.get(
    'DSQVLA_REPLAY_LOG',
    Path(__file__).resolve().parents[2] / 'logs/dsqvla/20261202_163252/run.log'))
FLOW_PREFIXES = ('Task: ', 'Plan: ', 'Step ', 'VLM check: ', 'Task complete: ',
                 'The VLM returned no steps', 'VLM found', 'Ignored VLM box')
REQUEST_KINDS = {'Split the task': 'decompose', 'List every visible object': 'locate',
                 'Robot step:': 'check'}
IMAGE = np.zeros((480, 640, 3), np.uint8)
MAX_FRAMES_PER_TASK = 1000

# Pixel boxes of the five recorded `bbox_2d` replies (norm1000) on a 640x480 frame.
RECORDED_BOXES = [(203, 253, 274, 336), (461, 239, 546, 316), (262, 179, 326, 240),
                  (198, 295, 275, 387), (192, 295, 275, 387)]


def recorded_session(path):
    """The typed tasks, the VLM replies in order and the task-flow lines of a run log."""
    tasks, replies, flow = [], [], []
    for line in path.read_text(encoding='utf-8').splitlines():
        message = line.split('] ', 1)[1] if line.startswith('[') else line
        if match := re.fullmatch(r"Task: (.*); asking the VLM for steps\.\.\.", message):
            tasks.append(ast.literal_eval(match.group(1)))
        if match := re.fullmatch(r'VLM reply in [\d.]+ s: (.*)', message):
            replies.append(ast.literal_eval(match.group(1)))
        elif message.startswith(FLOW_PREFIXES):
            flow.append(message)
    return tasks, replies, flow


def stub_client(replies, kinds):
    """An httpx client whose OpenAI-compatible server answers with `replies` in order."""
    pending = list(replies)

    def handler(request):
        body = json.loads(request.content)
        prompt = ' '.join(part.get('text', '') for part in body['messages'][1]['content'])
        kinds.append(next(kind for key, kind in REQUEST_KINDS.items() if key in prompt))
        return httpx.Response(200, json={'choices': [{'message': {'content': pending.pop(0)}}]})

    return httpx.Client(base_url='http://stub/v1', transport=httpx.MockTransport(handler))


def replay(tasks, replies, monkeypatch):
    """Type each task, ask for a step check every other frame and return the transcript."""
    kinds, messages, transcript = [], [], []
    monkeypatch.setattr(inference, 'VLMPlanner',
                        partial(VLMPlanner, client=stub_client(replies, kinds)))
    monkeypatch.setattr(inference.torch.cuda, 'is_available', lambda: False)
    system = object.__new__(inference.SQDecompositionSystem)
    system.cfg = inference.load_config(overrides=['planner.check_every_s=0'])
    system.log, system.scene, system.task_actions = messages.append, None, []
    system.init_grounding()
    if hasattr(system, 'init_planner'):  # absent at the baseline, where the planner is built per task
        system.init_planner()
    system.texts, system.bboxes = None, []
    frame_id, last_box = 0, None
    for task in tasks:
        system.handle([('task', task)])
        for index in range(MAX_FRAMES_PER_TASK):
            if index % 2 and system.task is not None and system.task.step is not None:
                system.handle([('check',)])
            system.update_task(IMAGE)
            observation = ObservationRef(frame_id, frame_id, float(frame_id), 100.0 + frame_id / 100,
                                         0.0, 'replay', 'live', None, 'calibration')
            box = system.grounding.begin_frame(observation, IMAGE, observation.host_monotonic_s)
            frame_id += 1
            if box is not None and box != last_box:
                messages.append(f'Box: {box}')
            last_box = box
            if system.task is None:
                break
            system.task.pool.submit(lambda: None).result()  # wait for the VLM thread
        else:
            pytest.fail(f'task {task!r} did not finish')
    transcript = [m for m in messages if m.startswith(FLOW_PREFIXES + ('Box: ',))]
    return transcript, kinds


@pytest.mark.skipif(not RUN_LOG.exists(), reason=f'recorded run log {RUN_LOG} is not available')
def test_recorded_vlm_session_replays_the_same_task_flow(monkeypatch):
    tasks, replies, recorded_flow = recorded_session(RUN_LOG)
    transcript, kinds = replay(tasks, replies, monkeypatch)
    if os.environ.get('DSQVLA_REPLAY_TRANSCRIPT'):
        Path(os.environ['DSQVLA_REPLAY_TRANSCRIPT']).write_text(
            '\n'.join(transcript + ['Requests: ' + ' '.join(kinds)]) + '\n', encoding='utf-8')
    assert len(kinds) == len(replies) == 75
    assert kinds.count('decompose') == 4 and kinds.count('locate') == 5
    assert [m for m in transcript if not m.startswith('Box: ')] == recorded_flow
    assert [m for m in transcript if m.startswith('Box: ')] == [f'Box: {b}' for b in RECORDED_BOXES]
    assert sum(m.startswith('Task complete: ') for m in transcript) == 4
