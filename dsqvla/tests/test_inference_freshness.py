import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from omegaconf import open_dict
from omegaconf.errors import ConfigKeyError

from dsqvla import inference
from dsqvla.grounding import FixedBoxSource
from dsqvla.decomposition.scene_records import ObservationRef, Validity


BOX = [2, 2, 9, 9]
SHAPE = (12, 12)


def mask(box):
    x1, y1, x2, y2 = box
    result = np.zeros(SHAPE, dtype=bool)
    result[y1:y2, x1:x2] = True
    return result


def fit(clouds, plane, n=1):
    return [dict(scale=np.full((n, 3), 0.02), trans=np.tile(cloud.mean(axis=0), (n, 1)),
                 rotate=np.tile(np.eye(3), (n, 1, 1)), shape=np.ones((n, 2)))
            for cloud in clouds]


def bad_fit(clouds, plane):
    raise RuntimeError('synthetic runner failure')


@pytest.fixture
def pipeline(monkeypatch, tmp_path):
    system = object.__new__(inference.SQDecompositionSystem)
    system.cfg = inference.load_config(overrides=[
        'grounding.min_box_px=3', 'segmentation.min_blob_area=1', 'superquadrics.min_points=4',
    ])
    system.run_dir = tmp_path
    messages = []
    system.log = messages.append
    system.init_grounding()
    system.runner = fit
    system.sq_labels, system.sq_results, system.sq_observation_id = [], [], None
    system.model, system.rays, system.table, system.plane = None, None, None, None
    system.predict_args, system.rng, system.edge_kernel = {}, None, None
    system.palette = np.zeros((2, 3), dtype=np.uint8)
    system.scene = system.window = None
    system.set_prompt(bboxes=[BOX], task_id='test-task', action_id='test-action')

    def fake_table(depth, *args):
        valid = np.isfinite(depth) & (depth > 0)
        ys, xs = np.nonzero(valid)
        return valid, valid, np.column_stack((xs / 100, ys / 100, depth[valid])), None

    clock = SimpleNamespace(now=30.0)
    monkeypatch.setattr(inference, 'time', SimpleNamespace(
        monotonic=lambda: clock.now, perf_counter=inference.time.perf_counter, time=lambda: 4000.0))
    monkeypatch.setattr(inference, 'fit_table', fake_table)
    inputs = SimpleNamespace(masks=np.array([mask(BOX)]), depth=np.ones(SHAPE, np.float32))
    calls = []

    def fake_segment(*args, bboxes=None):
        calls.append(bboxes)
        return [inputs.masks]

    monkeypatch.setattr(inference, 'segment_on_table', fake_segment)

    def step(index, now=None):
        clock.now = 30.0 + index / 16 if now is None else now
        system.count = index
        ref = ObservationRef(index, 100 + index, 10.0 * index, 30.0 + index / 16, 4000.0,
                             'test-run', 'live', None, 'calibration')
        frame = dict(color=np.zeros((*SHAPE, 3), np.uint8), depth=inputs.depth,
                     frame_number=ref.frame_number, timestamp=ref.timestamp_ms)
        state, _ = system.step(frame, ref)
        return state

    return SimpleNamespace(system=system, step=step, inputs=inputs, clock=clock, calls=calls,
                           messages=messages)


def test_runner_failure_keeps_display_but_withholds_serialized_geometry(pipeline):
    system = pipeline.system
    first = pipeline.step(0)
    assert first['selected_object'].validity == Validity.VALID
    display = system.sq_results
    system.runner = bad_fit
    second = pipeline.step(1)
    assert system.sq_results is display and system.sq_observation_id == 0
    assert not second['results'] and second['sq_observation_id'] is None
    selected = second['selected_object']
    assert selected.validity == Validity.FIT_FAILED and selected.sq_observation_id == 0
    assert not len(selected.primitives)
    assert any('synthetic runner failure' in message for message in pipeline.messages)
    system.save(second)
    frame_dir = system.run_dir / 'frame_000001'
    saved = json.loads((frame_dir / 'selected_object.json').read_text())
    assert saved['validity'] == 'FIT_FAILED' and not saved['primitives']
    assert saved['observation']['observation_id'] == 1
    with np.load(frame_dir / 'superquadrics.npz') as data:
        assert not len(data['records'])


class InputKeepingFit:
    """`fit` plus the runner's `last_inputs`, one identity-frame input per cloud."""

    def __init__(self):
        self.last_inputs = None

    def __call__(self, clouds, plane):
        self.last_inputs = [dict(points=np.full((4, 3), 0.25, np.float32), shift=c.mean(axis=0),
                                 scale=2.0, rotation=np.eye(3)) for c in clouds]
        return fit(clouds, plane)


def test_save_writes_the_network_input_only_for_frames_that_were_fitted(pipeline, monkeypatch):
    system = pipeline.system
    system.runner = InputKeepingFit()
    monkeypatch.setattr('dsqvla.inference_utils.utils.world_mesh',
                        lambda *args: (np.zeros((3, 3)), np.array([[0, 1, 2]])))
    state = pipeline.step(0)
    label = state['labels'][0]
    system.save(state)
    folder = system.run_dir / 'frame_000000'
    with np.load(folder / f'sf_input{label:02d}.npz') as data:
        np.testing.assert_array_equal(data['points'], system.runner.last_inputs[0]['points'])
        assert float(data['scale']) == 2.0 and int(data['frame_number']) == 100
    assert (folder / f'sf_input{label:02d}.ply').exists()

    system.runner = bad_fit
    system.count = 1
    failed = pipeline.step(1)
    assert failed['sf_inputs'] == []
    system.save(failed)
    assert not list((system.run_dir / 'frame_000001').glob('sf_input*'))


def test_cadence_skip_and_aged_fit_withhold_geometry(pipeline):
    pipeline.system.cfg.superquadrics.every_n_frames = 2
    first = pipeline.step(0)
    assert first['selected_object'].validity == Validity.VALID

    skipped = pipeline.step(1)
    assert skipped['selected_object'].validity == Validity.STALE
    assert not skipped['results'] and pipeline.system.sq_observation_id == 0

    aged = pipeline.step(2, now=31.2)
    assert aged['decomposed'] and aged['sq_observation_id'] == 2
    assert aged['selected_object'].validity == Validity.STALE
    assert not len(aged['selected_object'].primitives)


def test_save_rechecks_age_of_previous_step(pipeline, monkeypatch):
    state = pipeline.step(0)
    assert state['selected_object'].validity == Validity.VALID
    pipeline.clock.now = 31.01
    monkeypatch.setattr('dsqvla.inference_utils.utils.world_mesh',
                        lambda *args: (np.zeros((3, 3)), np.array([[0, 1, 2]])))
    pipeline.system.save(state)
    saved = json.loads((pipeline.system.run_dir / 'frame_000000/selected_object.json').read_text())
    assert saved['validity'] == 'STALE' and not saved['primitives']


def test_prompt_change_revokes_old_record(pipeline):
    system = pipeline.system
    first = pipeline.step(0)['selected_object']
    system.set_prompt(bboxes=[BOX], task_id='test-task', action_id='different-action')
    assert system.selected_object.validity == Validity.INVALIDATED
    assert not first.is_actionable(now_monotonic_s=pipeline.clock.now,
                                   prompt_version=system.grounding.prompt_version,
                                   max_age_s=1.0)
    next_record = pipeline.step(1)['selected_object']
    assert next_record.validity == Validity.VALID
    assert next_record.action_id == 'different-action' and next_record.target_id != first.target_id


def test_motion_requires_new_observation_without_replacing_target(pipeline):
    system = pipeline.system
    first = pipeline.step(0)['selected_object']
    system.invalidate('motion')
    assert system.selected_object.validity == Validity.INVALIDATED
    assert system.selected_object.reason == 'motion'
    assert not first.is_actionable(now_monotonic_s=pipeline.clock.now,
                                   prompt_version=system.grounding.prompt_version,
                                   max_age_s=1.0)
    assert pipeline.step(0)['selected_object'].validity == Validity.INVALIDATED
    new = pipeline.step(1)['selected_object']
    assert new.validity == Validity.VALID
    assert new.target_id == first.target_id and new.request_id != first.request_id


@pytest.mark.parametrize('case, expected', [
    ('empty', Validity.EMPTY_MASK), ('zero-depth', Validity.INVALID_DEPTH),
    ('few', Validity.TOO_FEW_POINTS), ('no-primitives', Validity.NO_PRIMITIVES),
    ('ambiguous', Validity.AMBIGUOUS),
])
def test_non_actionable_cases_with_reason(pipeline, case, expected):
    if case == 'empty':
        pipeline.inputs.masks = np.zeros((0, *SHAPE), dtype=bool)
    elif case == 'zero-depth':
        pipeline.inputs.depth.fill(0)
        pipeline.inputs.masks = np.zeros((0, *SHAPE), dtype=bool)
    elif case == 'few':
        pipeline.inputs.masks = np.array([mask([2, 2, 3, 3])])
    elif case == 'no-primitives':
        pipeline.system.runner = lambda clouds, plane: fit(clouds, plane, n=0)
    elif case == 'ambiguous':
        pipeline.inputs.masks = np.array([mask([2, 2, 8, 9]), mask([3, 2, 9, 9])])
    state = pipeline.step(0)
    selected = state['selected_object']
    assert selected.validity == expected and selected.reason
    assert not len(selected.primitives)
    assert all(not len(result['scale']) for result in state['results'])


def test_frame_local_label_can_change_without_replacing_target(pipeline):
    pipeline.inputs.masks = np.array([mask([0, 0, 3, 3]), mask(BOX)])
    first = pipeline.step(0)['selected_object']
    pipeline.inputs.masks = pipeline.inputs.masks[::-1]
    second = pipeline.step(1)['selected_object']
    assert first.validity == second.validity == Validity.VALID
    assert first.target_id == second.target_id and first.request_id == second.request_id
    assert first.instance_label == 2 and second.instance_label == 1
    assert int(second.primitives['instance'][0]) == 1
    assert second.sq_observation_id == 1
    assert pipeline.calls == [None, None]  # Candidate IoUs are measured before FastSAM picks one.


def test_overlay_shows_only_the_box_selected_mask(pipeline):
    other = mask([0, 0, 3, 3])
    pipeline.inputs.masks = np.array([other, mask(BOX)])
    state = pipeline.step(0)
    assert state['masks'].shape[0] == 2  # index kept, so the colour matches the 3D view
    assert not state['masks'][0].any() and np.array_equal(state['masks'][1], mask(BOX))
    assert pipeline.system.selection_note == ''

    pipeline.inputs.masks = np.array([mask([2, 2, 8, 9]), mask([3, 2, 9, 9])])
    state = pipeline.step(1)
    assert not state['masks'].any()
    assert pipeline.system.selection_note == 'no target: AMBIGUOUS'


def test_ambiguity_margin_with_close_but_distinct_ious(pipeline):
    winner = mask(BOX)
    runner_up = winner.copy()
    runner_up[2, 2] = False
    pipeline.inputs.masks = np.array([runner_up, winner])
    assert pipeline.step(0)['selected_object'].validity == Validity.AMBIGUOUS
    pipeline.system.grounding.ambiguity_iou_margin = 0.01
    selected = pipeline.step(1)['selected_object']
    assert selected.validity == Validity.VALID and selected.instance_label == 2


def test_text_and_multiple_boxes_keep_original_prompt_route(pipeline):
    boxes = [[1, 1, 4, 4], BOX]
    pipeline.system.set_prompt(texts='mug', bboxes=boxes)
    state = pipeline.step(0)
    assert pipeline.calls == [boxes]
    assert state['texts'] == ['mug'] and state['decomposed']
    assert state['selected_object'] is None and state['sq_observation_id'] == 0


def test_run_binds_sdk_frame_to_host_receive_clock(pipeline, monkeypatch):
    system = pipeline.system
    frame = dict(color=np.zeros((*SHAPE, 3), np.uint8), depth=pipeline.inputs.depth,
                 frame_number=321, timestamp=9876.5)
    frames = iter([frame, None])
    system.camera = SimpleNamespace(bag='/test/replay.db3', read=lambda: next(frames))
    system.run_id = 'recording-run'
    system.calibration_version = 'intrinsics-hash'
    system.stdin = SimpleNamespace(poll=lambda: [])
    system.cfg.logging.save_every_frame = True
    saved = []
    monkeypatch.setattr(system, 'save', saved.append)
    monkeypatch.setattr(system, 'close', lambda: None)
    system.run()
    assert len(saved) == 1
    assert saved[0]['selected_object'].observation == ObservationRef(
        0, 321, 9876.5, 30.0, 4000.0, 'recording-run', 'bag', '/test/replay.db3',
        'intrinsics-hash')
    assert any('9876.5 ms -> 30.0 monotonic s, 4000.0 Unix s' in line
               for line in pipeline.messages)


@pytest.mark.parametrize('settings', [(True, True, True, True), (False, True, False, False)])
def test_superflex_runner_receives_original_preprocessing_args(pipeline, monkeypatch, settings):
    arguments = []
    for mode, value in zip(('denoise', 'complete', 'canonical', 'uniform'), settings):
        pipeline.system.cfg.superquadrics[mode] = value
    pipeline.system.cfg.superquadrics.checkpoint_dir = 'checkpoints/explicit'
    pipeline.system.cfg.superquadrics.device = 'cpu'
    monkeypatch.setattr(inference, 'make_runner',
                        lambda **kw: arguments.append(kw) or SimpleNamespace(device='cpu'))
    pipeline.system.init_superquadrics()
    assert arguments == [dict(checkpoint_dir=inference.repo_path('checkpoints/explicit'),
                              device='cpu', denoise=settings[0], complete=settings[1],
                              canonical=settings[2], uniform=settings[3])]


def test_commands_update_prompts_and_loop_flags(pipeline):
    system = pipeline.system
    system.task_actions, system.running, system.save_requested = [], True, False
    system.handle([('text', 'mug'), ('bbox', [1, 1, 4, 4]), ('save',), ('check',), ('help',),
                   ('task', 'lift the mug'), ('unknown',)])
    assert system.texts == ['mug'] and system.bboxes == [[1, 1, 4, 4]]
    assert system.save_requested and system.pending_task == 'lift the mug' and system.running
    assert not system.task_actions
    assert 'No VLM task step is active; start one with v <task>.' in pipeline.messages
    assert inference.COMMAND_HELP in pipeline.messages
    system.handle([('clear_bboxes',)])
    assert system.texts == ['mug'] and system.bboxes == []
    system.handle([('clear',), ('quit',)])
    assert not system.prompted and not system.running


def test_runs_started_in_the_same_second_get_separate_folders(tmp_path, monkeypatch):
    from dsqvla.inference_utils import utils
    monkeypatch.setattr(utils.time, 'strftime', lambda fmt: '20261207_120000')
    first, second = utils.make_run_dir(tmp_path), utils.make_run_dir(tmp_path)
    assert first.name == '20261207_120000' and second.name == '20261207_120000_1'


def test_planner_is_built_once_from_config_and_closed_with_the_system(pipeline):
    system = pipeline.system
    system.cfg.planner.check_every_s = 3
    system.init_planner()
    planner = system.planner
    assert system.check_every_s == 3 and planner.bbox_format == system.cfg.planner.bbox_format
    system.count, system.camera, system.window = 0, SimpleNamespace(stop=lambda: None), None
    system.log = Mock()
    system.close()
    assert planner.client.is_closed


def test_missing_check_interval_falls_back_to_the_default(pipeline):
    system = pipeline.system
    with open_dict(system.cfg):
        del system.cfg.planner['check_every_s']
    system.init_planner()
    assert system.check_every_s == inference.DEFAULT_CHECK_EVERY_S
    system.planner.close()


def test_close_works_before_the_loop_has_started(pipeline):
    system = pipeline.system
    system.planner = Mock()
    system.camera, system.log = Mock(), Mock()
    system.close()
    system.log.assert_any_call('Processed 0 frames; shutting down.')
    system.planner.close.assert_called_once()


def test_planner_client_is_closed_when_a_later_startup_step_fails(monkeypatch):
    planner = Mock()
    cls = inference.SQDecompositionSystem
    monkeypatch.setattr(cls, 'init_logging', lambda self: None)
    monkeypatch.setattr(cls, 'init_planner', lambda self: setattr(self, 'planner', planner))
    monkeypatch.setattr(cls, 'init_grounding', lambda self: None)
    monkeypatch.setattr(cls, 'init_segmenter', Mock(side_effect=RuntimeError('no GPU')))
    with pytest.raises(RuntimeError, match='no GPU'):
        cls(cfg=None)
    planner.close.assert_called_once()


def test_set_override_must_name_an_existing_key():
    cfg = inference.load_config(overrides=['planner.check_every_s=5', 'segmentation.table.min_depth=0.3'])
    assert cfg.planner.check_every_s == 5 and cfg.segmentation.table.min_depth == 0.3
    with pytest.raises(ConfigKeyError, match='check_evry_s'):
        inference.load_config(overrides=['planner.check_evry_s=5'])


@pytest.mark.parametrize('command, texts, bboxes', [
    (('bbox', [1, 1, 4, 4]), None, []),
    (('text', 'mug'), ['mug'], []),
])
def test_manual_prompt_during_a_vlm_task_drops_the_vlm_box(pipeline, command, texts, bboxes):
    system = pipeline.system
    system.set_prompt(box_source=FixedBoxSource(BOX), task_id='task-1', action_id='step-1')
    system.task, system.task_actions = SimpleNamespace(close=lambda: None), []
    pipeline.step(0)
    assert system.bboxes == [BOX]  # the located target box is shown as the prompt
    system.handle([command])
    assert system.task is None
    assert system.texts == texts and system.bboxes == bboxes
    if command[0] == 'bbox':
        assert system.grounding.active and pipeline.step(1)['bboxes'] == [[1, 1, 4, 4]]


def test_hand_drawn_box_is_recorded_as_a_manual_target(pipeline):
    pipeline.system.set_prompt(bboxes=[BOX])
    selected = pipeline.step(0)['selected_object']
    assert selected.task_id == 'manual' and selected.target_id.startswith('manual/target-')
