"""
Single-camera superquadric decomposition: RealSense -> table RANSAC -> FastSAM -> SuperFlex.

Runs from the repository root (or through `dsqvla/inference.sh`):

    python -m dsqvla.inference --prompt "mug, red can"
    python -m dsqvla.inference --record                       # camera.db3 in the run folder
    python -m dsqvla.inference --bag logs/dsqvla/<run>/camera.db3 --no-window
    python -m dsqvla.inference --bbox 200 150 320 300 --set superquadrics.max_instances=4
    python -m dsqvla.inference --task "put the red cube in the bowl"   # VLM task mode

Without any text or box prompt only the camera and the table plane are updated: FastSAM and
SuperFlex run once a prompt arrives (`SQDecompositionSystem.set_prompt` is the entry point for a
planner). A single box without text selects one target instance (`dsqvla.grounding`): the overlay
then shows only that instance (none if the box is empty or ambiguous), and `selected_object.json`
reports the fit qualified for that target, if any.
"""

# === Python standard libraries ===
import argparse
from hashlib import sha256
import time
from uuid import uuid4

# === Third party libraries ===
import cv2 as cv
import numpy as np
from omegaconf import OmegaConf
import torch

# === Decomposition module libraries ===
from dsqvla.grounding import BoxSource, FixedBoxSource, GroundingBridge, select_instance
from dsqvla.inference_utils.utils import (
    COMMAND_HELP, DEFAULT_CONFIG, load_config, Logger, make_run_dir, repo_path, save_frame,
    StdinCommands)
from dsqvla.inference_utils.visualization import CvWindow, ViserScene
from dsqvla.decomposition.bgrem_utils import (
    camera_rays, clean_labels, fit_table, instance_cloud, paint_labels, TableParams)
from dsqvla.decomposition.camera import RealSenseCamera
from dsqvla.decomposition.fastsam_utils import (
    color_palette, load_fastsam, parse_prompt, segment_on_table)
from dsqvla.decomposition.scene_records import ObservationRef, Validity
from dsqvla.decomposition.superflex_utils import make_runner
from dsqvla.planner.dsqvla_planner import TaskSession, VLMPlanner

IDLE_STATUS = 'waiting for a prompt: drag a box, or type t <text> / b x1 y1 x2 y2'
MANUAL_PROMPT_COMMANDS = ('text', 'bbox', 'clear_bboxes', 'clear')
# Same as `planner.check_every_s` in config.yaml, for a custom --config that leaves it out.
DEFAULT_CHECK_EVERY_S = 2.0


def check_bboxes(bboxes):
    """`[[x1, y1, x2, y2], ...]` as ints with x1 <= x2 and y1 <= y2."""
    checked = []
    for box in bboxes or []:
        if len(box) != 4:
            raise ValueError(f'box prompts need x1 y1 x2 y2, got {list(box)}')
        x1, y1, x2, y2 = (int(v) for v in box)
        checked.append([min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)])
    return checked


class SQDecompositionSystem:
    """Camera, segmenter and superquadric runner driven by one sequential loop."""

    task: TaskSession | None = None
    pending_task: str | None = None
    task_count = 0
    count = 0  # frames processed; close() reports it even if run() never started
    selection_note = ''

    def __init__(self, cfg, task=None):
        self.cfg = cfg
        self.pending_task, self.task_actions = task, []
        self.init_logging()
        self.init_planner()
        try:
            self.init_grounding()
            self.init_segmenter()
            self.init_superquadrics()
            # Last, so a recording does not start while the networks are still loading.
            self.init_camera()
            self.init_interfaces()
        except BaseException:
            self.planner.close()
            raise

    def init_logging(self):
        self.run_dir = make_run_dir(self.cfg.logging.root)
        self.run_id = uuid4().hex
        self.log = Logger(self.run_dir / 'run.log')
        OmegaConf.save(self.cfg, self.run_dir / 'config.yaml')
        self.log(f'Run folder: {self.run_dir}')

    def init_planner(self):
        """The VLM client, built once so a bad `planner:` setting fails at startup."""
        settings = dict(self.cfg.planner)
        self.check_every_s = settings.pop('check_every_s', DEFAULT_CHECK_EVERY_S)
        self.planner = VLMPlanner(**settings, log=self.log)

    def init_grounding(self):
        self.grounding = GroundingBridge(check_bboxes, self.log, **dict(self.cfg.get('grounding', {})))

    def init_segmenter(self):
        seg = self.cfg.segmentation
        self.model, self.device = load_fastsam(repo_path(seg.weights), seg.device)
        self.predict_args = dict(device=self.device, conf=seg.conf, iou=seg.iou,
                                 imgsz=seg.img_size)
        self.table = TableParams.from_dict(dict(seg.table))
        self.configure_prompt(seg.prompt, seg.bboxes)
        self.palette = color_palette(32)
        self.plane = None
        self.rng = np.random.default_rng(0)
        self.edge_kernel = cv.getStructuringElement(cv.MORPH_RECT, (3, 3))
        self.log(f'FastSAM {seg.weights} on {self.device}')

    def init_superquadrics(self):
        sq = self.cfg.superquadrics
        self.runner = None
        self.sq_labels, self.sq_results, self.sq_inputs = [], [], []
        self.sq_observation_id = None
        if not sq.enabled:
            self.log('Superquadrics disabled.')
            return
        self.runner = make_runner(checkpoint_dir=repo_path(sq.checkpoint_dir),
                                  device=sq.device or None, denoise=sq.denoise,
                                  complete=sq.complete, canonical=sq.canonical,
                                  uniform=sq.uniform)
        self.log(f'SuperFlex ({sq.checkpoint_dir or "default checkpoint"}) on '
                 f'{self.runner.device}')

    def init_camera(self):
        cam = self.cfg.camera
        record = str(self.run_dir / 'camera.db3') if cam.record == 'auto' else repo_path(cam.record)
        self.camera = RealSenseCamera(serial=str(cam.serial), bag=repo_path(cam.bag),
                                      record=record, color=tuple(cam.color),
                                      depth=tuple(cam.depth), filters=tuple(cam.filters),
                                      median_blur=cam.median_blur).start()
        self.rays = camera_rays(self.camera.k, self.camera.width, self.camera.height)
        calibration = (self.camera.device_serial, self.camera.width, self.camera.height,
                       self.camera.k)
        self.calibration_version = sha256(repr(calibration).encode('ascii')).hexdigest()
        self.log(f'Camera {self.camera.description}, {self.camera.width}x{self.camera.height}'
                 + (f', recording to {record}' if record else ''))

    def init_interfaces(self):
        vis = self.cfg.visualization
        self.window = CvWindow(self.palette) if vis.window else None
        self.scene = ViserScene(self.palette, vis.viser_port, vis.point_size) if vis.viser else None
        if self.scene:
            self.log(f'viser at http://localhost:{vis.viser_port}')
        self.stdin = StdinCommands(self.log)
        self.log(COMMAND_HELP)
        self.log_prompt()

    @property
    def prompted(self):
        return bool(self.texts or self.bboxes or self.grounding.active)

    def log_prompt(self):
        if self.prompted:
            self.log(f'Prompt: texts={self.texts or []} boxes={self.bboxes}')
        else:
            self.log(f'No prompt; {IDLE_STATUS}.')

    def configure_prompt(self, texts=None, bboxes=None, *, box_source: BoxSource | None = None,
                         task_id='manual', action_id='ground'):
        if isinstance(texts, str):
            texts = parse_prompt(texts)
        if box_source is not None and (texts or bboxes):
            raise ValueError('A box source cannot be combined with manual prompts')
        if box_source is None and not texts and bboxes and len(bboxes) == 1:
            box_source = FixedBoxSource(bboxes[0])
        checked = [] if box_source is not None else check_bboxes(bboxes)
        self.texts = [str(t) for t in texts] if texts else None
        self.bboxes = checked
        self.grounding.set_source(box_source, task_id, action_id)

    @property
    def selected_object(self):
        return self.grounding.current_record(time.monotonic())

    def invalidate(self, reason):
        self.grounding.invalidate(reason)
        if self.grounding.active:
            self.bboxes = []

    def set_prompt(self, texts=None, bboxes=None, *, box_source: BoxSource | None = None,
                   task_id='manual', action_id='ground'):
        """
        Replace the prompts: `texts` is a comma-separated string or a list of strings, `bboxes`
        a list of `[x1, y1, x2, y2]` in colour-image pixels. Alternatively supply a `box_source`.
        With no prompt or source, the loop goes idle.
        """
        self.configure_prompt(texts, bboxes, box_source=box_source,
                              task_id=task_id, action_id=action_id)
        self.log_prompt()
        if not self.prompted:
            self.sq_labels, self.sq_results, self.sq_inputs = [], [], []
            self.sq_observation_id = None
            if self.scene:
                self.scene.update_cloud(np.zeros((0, 3)), np.zeros(0))
                self.scene.update_superquadrics([], [], self.cfg.superquadrics.mesh_resolution)
            # Hand the cached segmentation buffers back while nothing is being segmented.
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def handle(self, commands):
        """Apply `parse_command` / `CvWindow` command tuples in order; a manual prompt ends a task."""
        handlers = {
            'text': lambda text: self.set_prompt(text, self.bboxes),
            'bbox': lambda box: self.set_prompt(self.texts, self.bboxes + [box]),
            'clear_bboxes': lambda: self.set_prompt(self.texts, []),
            'clear': self.set_prompt,
            'task': lambda task: setattr(self, 'pending_task', task),
            'check': lambda: self.queue_task_action('check'),
            'next': lambda: self.queue_task_action('next'),
            'retry': lambda: self.queue_task_action('retry'),
            'save': lambda: setattr(self, 'save_requested', True),
            'quit': lambda: setattr(self, 'running', False),
            'help': lambda: self.log(COMMAND_HELP),
        }
        for name, *args in commands:
            if name in MANUAL_PROMPT_COMMANDS and self.task is not None:
                self.end_task()
                self.bboxes = []  # the shown box came from the VLM, not from the user
            if name in handlers:
                handlers[name](*args)

    def queue_task_action(self, name):
        if self.task is None or self.task.step is None:
            self.log('No VLM task step is active; start one with v <task>.')
        else:
            self.task_actions.append(name)

    def update_task(self, color):
        """Start a pending VLM task, run queued task commands and apply finished VLM calls."""
        if self.pending_task is not None:
            self.end_task()
            self.set_prompt()
            self.task_count += 1
            self.task = TaskSession(self.planner, self.pending_task, color, self.log,
                                    self.check_every_s)
            self.pending_task = None
        if self.task is None:
            return
        actions, self.task_actions = self.task_actions, []
        for action in actions:
            if action == 'check':
                self.task.check(color)
            elif action == 'next':
                self.apply_task_event(self.task.advance(color))
            elif action == 'retry':
                self.apply_task_event(('step', self.task.index, self.task.step))
            if self.task is None:
                return
        self.apply_task_event(self.task.poll(color))

    def apply_task_event(self, event):
        if event is None:
            return
        if event[0] == 'done':
            self.end_task()
            self.set_prompt()
            return
        index = event[1]
        self.set_prompt(box_source=self.task.box_source(), task_id=f'task-{self.task_count}',
                        action_id=f'step-{index + 1}')

    def end_task(self):
        if self.task is not None:
            self.task.close()
            self.task, self.task_actions = None, []

    def decompose(self, points, ids, observation_id):
        """Fit superquadrics to the first `max_instances` large-enough instances; keeps the last result on failure."""
        sq = self.cfg.superquadrics
        labels, clouds = [], []
        for label in np.unique(ids):
            cluster = points[ids == label]
            if label > 0 and len(cluster) >= sq.min_points:
                labels.append(int(label))
                clouds.append(cluster)
        labels, clouds = labels[:sq.max_instances], clouds[:sq.max_instances]
        try:
            results = self.runner(clouds, self.plane) if clouds else []
            if len(results) != len(labels):
                raise ValueError('SuperFlex returned a different number of fits than clouds')
        except Exception as error:      # a bad frame must not end the session
            self.log(f'SuperFlex failed: {error}')
            return False
        # The exact network input of this call; a runner without `last_inputs` saves none.
        inputs = getattr(self.runner, 'last_inputs', None) if clouds else []
        self.sq_labels, self.sq_results = labels, results
        self.sq_inputs = inputs if inputs is not None and len(inputs) == len(labels) else []
        self.sq_observation_id = observation_id
        return True

    def step(self, frame, observation: ObservationRef):
        """Process one frame; returns the state `save_frame` writes, plus stage timings (ms)."""
        seg, sq = self.cfg.segmentation, self.cfg.superquadrics
        start = time.perf_counter()
        self.selection_note = ''
        box = self.grounding.begin_frame(observation, frame['color'], time.monotonic())
        grounding = self.grounding.active
        if grounding:
            self.bboxes = [list(box)] if box is not None else []
            if box is None:
                self.selection_note = 'waiting for the target box'
        in_volume, above, points, self.plane = fit_table(
            frame['depth'], self.rays, self.table, self.plane, self.rng, self.edge_kernel)
        if not self.prompted or (grounding and box is None):
            state = dict(frame, above=above, masks=np.zeros((0, *above.shape), bool), texts=None,
                         bboxes=[], plane=self.plane, points=np.zeros((0, 3)), ids=np.zeros(0),
                         labels=[], results=[], sf_inputs=[], decomposed=False,
                         sq_observation_id=None,
                         selected_object=self.selected_object)
            return state, {'segment': 0.0, 'superquadrics': 0.0}
        masks = segment_on_table(self.model, [frame['color']], [(in_volume, above)], self.texts,
                                 self.predict_args, seg.max_mask_ratio, seg.min_blob_area,
                                 seg.min_above_ratio, bboxes=None if grounding else self.bboxes)[0]
        label, shown = None, masks
        if box is not None:
            label, selection_status, reason = select_instance(
                masks, box, self.grounding.ambiguity_iou_margin)
            silhouettes = np.where(masks[label - 1], label, 0) if label is not None else \
                np.zeros(above.shape, np.int32)
            # Only the box's instance is shown and saved; its index (and colour) is kept.
            shown = np.zeros_like(masks)
            if label is not None:
                shown[label - 1] = masks[label - 1]
            else:
                self.selection_note = f'no target: {selection_status.value}'
        else:
            silhouettes = paint_labels(masks, frame['depth'].shape)
        labels = clean_labels(silhouettes, above, seg.min_blob_area)
        points, ids = instance_cloud(labels, in_volume, points)
        segmented = time.perf_counter()

        fit_due = self.runner is not None and self.count % sq.every_n_frames == 0
        decomposed = fit_due and self.decompose(points, ids, observation.observation_id)
        finished = time.perf_counter()
        if box is not None:
            fit_status = None if decomposed else (Validity.FIT_FAILED if fit_due else Validity.STALE)
            self.grounding.finish_frame(frame['depth'], masks, label, (selection_status, reason),
                                        ids, sq.min_points, fit_status, self.sq_observation_id,
                                        self.sq_labels, self.sq_results)

        # Cached meshes remain visible, but are never serialized as this frame's results.
        state = dict(frame, above=above, masks=shown, texts=self.texts, bboxes=list(self.bboxes),
                     plane=self.plane, points=points, ids=ids,
                     labels=self.sq_labels if decomposed else [],
                     results=self.sq_results if decomposed else [],
                     sf_inputs=self.sq_inputs if decomposed else [], decomposed=decomposed,
                     sq_observation_id=self.sq_observation_id if decomposed else None,
                     selected_object=self.selected_object)
        timings = {'segment': 1e3 * (segmented - start), 'superquadrics': 1e3 * (finished - segmented)}
        return state, timings

    def show(self, state, timings, fps):
        primitives = sum(len(r['scale']) for r in self.sq_results)
        n_masks = int(np.count_nonzero(state['masks'].any(axis=(1, 2)))) if len(state['masks']) else 0
        status = (f'{fps:4.1f} FPS | {n_masks} masks | {len(self.sq_labels)} obj, '
                  f'{primitives} SQ | seg {timings["segment"]:.0f} ms, '
                  f'SQ {timings["superquadrics"]:.0f} ms') if self.prompted else IDLE_STATUS
        if self.prompted and self.selection_note:
            status += f' | {self.selection_note}'
        if self.scene and self.prompted:
            self.scene.update_cloud(state['points'], state['ids'])
            if state['decomposed']:
                self.scene.update_superquadrics(self.sq_labels, self.sq_results,
                                                self.cfg.superquadrics.mesh_resolution)
        if self.window:
            self.handle(self.window.show(state['color'], state['masks'], self.texts, self.bboxes,
                                         status))
        elif self.prompted and self.count % 30 == 0:
            self.log(status)

    def save(self, state):
        folder = self.run_dir / f'frame_{self.count:06d}'
        if state['selected_object'] is not None:
            record = state['selected_object'].qualified(
                now_monotonic_s=time.monotonic(), prompt_version=self.grounding.prompt_version,
                max_age_s=self.grounding.max_observation_age_s)
            state = dict(state, selected_object=record)
        failed = save_frame(folder, state, self.palette, self.cfg.segmentation.table.plane_clearance,
                            self.cfg.superquadrics.min_points,
                            self.cfg.superquadrics.mesh_resolution)
        self.log(f'Saved {folder.name}' + (f' (failed: {failed})' if failed else ''))

    def run(self):
        self.running, self.save_requested, self.count = True, False, 0
        fps = 0.0
        try:
            while self.running:
                self.handle(self.stdin.poll())
                frame = self.camera.read()
                received_monotonic, received_wall = time.monotonic(), time.time()
                if frame is None:
                    self.log('End of recording.')
                    break
                observation = ObservationRef(
                    self.count, int(frame['frame_number']), float(frame['timestamp']),
                    received_monotonic, received_wall, self.run_id,
                    'bag' if self.camera.bag else 'live', self.camera.bag or None,
                    self.calibration_version)
                self.update_task(frame['color'])
                if self.count == 0:
                    self.log(f'Run {self.run_id} clock pair (SDK to host receive): '
                             f'{observation.timestamp_ms} ms -> {received_monotonic} monotonic s, '
                             f'{received_wall} Unix s; calibration={self.calibration_version}')
                start = time.perf_counter()
                state, timings = self.step(frame, observation)
                elapsed = time.perf_counter() - start
                fps = 0.9 * fps + 0.1 / elapsed if fps else 1.0 / elapsed
                if self.save_requested or self.cfg.logging.save_every_frame:
                    self.save(state)
                    self.save_requested = False
                self.show(state, timings, fps)
                self.count += 1
        except KeyboardInterrupt:
            pass
        finally:
            self.close()

    def close(self):
        self.log(f'Processed {self.count} frames; shutting down.')
        self.end_task()
        self.planner.close()
        self.camera.stop()
        if self.window:
            self.window.close()
        if self.scene:
            self.scene.close()
        self.log.close()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', default=str(DEFAULT_CONFIG))
    parser.add_argument('--bag', help='replay this recording (.db3 / .bag) instead of the camera')
    parser.add_argument('--record', nargs='?', const='auto',
                        help='record the live session to this .db3 (default: the run folder)')
    parser.add_argument('--serial', help='camera serial number')
    parser.add_argument('--prompt', help='comma-separated text prompts')
    parser.add_argument('--bbox', type=int, nargs=4, action='append',
                        metavar=('X1', 'Y1', 'X2', 'Y2'), help='box prompt; repeatable')
    parser.add_argument('--task', help='VLM task, e.g. "put the red cube in the bowl"')
    parser.add_argument('--checkpoint-dir', help='SuperFlex checkpoint folder')
    parser.add_argument('--no-sq', action='store_true', help='segmentation only')
    parser.add_argument('--no-window', action='store_true')
    parser.add_argument('--no-viser', action='store_true')
    parser.add_argument('--save-every-frame', action='store_true')
    parser.add_argument('--set', nargs='+', default=[], metavar='KEY=VALUE',
                        help='config overrides, e.g. segmentation.conf=0.6')
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config, args.set)
    flags = {'camera.bag': args.bag, 'camera.record': args.record, 'camera.serial': args.serial,
             'segmentation.prompt': args.prompt, 'segmentation.bboxes': args.bbox,
             'superquadrics.checkpoint_dir': args.checkpoint_dir,
             'superquadrics.enabled': False if args.no_sq else None,
             'visualization.window': False if args.no_window else None,
             'visualization.viser': False if args.no_viser else None,
             'logging.save_every_frame': True if args.save_every_frame else None}
    for key, value in flags.items():
        if value is not None:
            OmegaConf.update(cfg, key, value)
    SQDecompositionSystem(cfg, task=args.task).run()


if __name__ == '__main__':
    main()
