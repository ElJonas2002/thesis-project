"""Config loading, logging, runtime commands and run-folder writers for `dsqvla.inference`."""
import itertools
import json
import os
import select
import sys
import time
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from dsqvla.decomposition.bgrem_utils import write_ply, write_snapshot
from dsqvla.decomposition.fastsam_utils import label_rgb, write_capture
from dsqvla.decomposition.sq_records import superquadric_records, world_mesh
from dsqvla.decomposition.superflex_utils import input_to_camera

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = Path(__file__).resolve().parent / 'config.yaml'

COMMAND_HELP = ('t <text>: text prompt (comma-separated, empty clears it) | '
                'b x1 y1 x2 y2: add a box prompt | c: clear prompts (wait) | s: save frame | '
                'v <task>: VLM task | n: ask the VLM if the step is done | f: force next step | '
                'r: re-ask the VLM for the box | q: quit')


def load_config(path=DEFAULT_CONFIG, overrides=()):
    """
    YAML config merged with `key.sub=value` overrides. An override must name a key that exists
    in the file, so a typo raises ConfigKeyError instead of being silently ignored.
    """
    config = OmegaConf.load(path)
    OmegaConf.set_struct(config, True)
    return OmegaConf.merge(config, OmegaConf.from_dotlist(list(overrides)))


def repo_path(path):
    """`path` resolved against the repository root; empty stays empty."""
    if not path:
        return ''
    return str(path if os.path.isabs(path) else REPO_ROOT / path)


def make_run_dir(root):
    """A new `<root>/<YYYYmmdd_HHMMSS>` folder; `_1`, `_2`, ... when that second is taken."""
    stamp = Path(repo_path(root)) / time.strftime('%Y%m%d_%H%M%S')
    stamp.parent.mkdir(parents=True, exist_ok=True)
    for attempt in itertools.count():
        folder = stamp.with_name(f'{stamp.name}_{attempt}') if attempt else stamp
        try:
            folder.mkdir()
        except FileExistsError:
            continue
        return folder


class Logger:
    """Timestamped messages to stdout and to `run.log` in the run folder."""

    def __init__(self, path=None):
        self.file = open(path, 'a') if path else None

    def __call__(self, message):
        line = f'{time.strftime("[%H:%M:%S]")} {message}'
        print(line, flush=True)
        if self.file:
            self.file.write(line + '\n')
            self.file.flush()

    def close(self):
        if self.file:
            self.file.close()


def parse_command(line):
    """
    One stdin line as a command tuple: ('text', str), ('bbox', [x1, y1, x2, y2]), ('clear',),
    ('save',), ('quit',), ('help',), ('task', str), ('check',), ('next',) or ('retry',);
    None for a blank line. Raises ValueError otherwise.
    """
    key, _, arg = line.strip().partition(' ')
    if not key:
        return None
    if key == 't':
        return ('text', arg.strip())
    if key == 'v':
        if not arg.strip():
            raise ValueError('v needs a task, e.g. v put the red cube in the bowl')
        return ('task', arg.strip())
    if key == 'b':
        values = arg.replace(',', ' ').split()
        if len(values) != 4:
            raise ValueError('b needs four numbers: x1 y1 x2 y2')
        x1, y1, x2, y2 = (int(float(v)) for v in values)
        return ('bbox', [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)])
    simple = {'c': 'clear', 's': 'save', 'q': 'quit', 'h': 'help', 'n': 'check', 'f': 'next',
              'r': 'retry'}
    if key in simple and not arg:
        return (simple[key],)
    raise ValueError(f'unknown command {line.strip()!r}')


class StdinCommands:
    """Non-blocking reader of `parse_command` lines from stdin (POSIX `select`)."""

    def __init__(self, log):
        self.log = log
        self.open = sys.stdin is not None and not sys.stdin.closed
        self.fd = sys.stdin.fileno() if self.open else None
        self.pending = ''

    def poll(self):
        # Raw reads: sys.stdin's buffer would hide queued lines from select().
        while self.open and select.select([self.fd], [], [], 0)[0]:
            chunk = os.read(self.fd, 4096)
            if not chunk:
                self.open = False
                break
            self.pending += chunk.decode(errors='replace')
        *lines, self.pending = self.pending.split('\n')
        commands = []
        for line in lines:
            try:
                command = parse_command(line)
            except ValueError as error:
                self.log(f'{error}. {COMMAND_HELP}')
                continue
            if command:
                commands.append(command)
        return commands


def write_mesh_ply(path, vertices, faces, rgb):
    """Binary PLY triangle mesh with one colour for every vertex."""
    header = ('ply\nformat binary_little_endian 1.0\n'
              f'element vertex {len(vertices)}\n'
              'property float x\nproperty float y\nproperty float z\n'
              'property uchar red\nproperty uchar green\nproperty uchar blue\n'
              f'element face {len(faces)}\nproperty list uchar int vertex_indices\n'
              'end_header\n')
    vertex = np.zeros(len(vertices), [('xyz', '<f4', 3), ('rgb', 'u1', 3)])
    vertex['xyz'], vertex['rgb'] = vertices, rgb
    face = np.zeros(len(faces), [('n', 'u1'), ('idx', '<i4', 3)])
    face['n'], face['idx'] = 3, faces
    with open(path, 'wb') as f:
        f.write(header.encode('ascii'))
        f.write(vertex.tobytes())
        f.write(face.tobytes())


def save_frame(folder, state, palette, plane_clearance, min_points, mesh_resolution):
    """
    Dump one processed frame into `folder`.

    Writes the capture PNGs and `info.txt`, the per-instance clouds and `plane.npz` in the
    layout `scripts/superdec_offline.py` reads, `superquadrics.npz` (SUPERQUADRIC_DTYPE
    records) and one `sq_objNN.ply` mesh per instance (not `obj*`, which the bench globs).
    For each fitted instance, `sf_inputNN.npz` holds the exact SuperFlex input (normalised
    `points`, with `shift`, `scale` and `rotation` back to the camera frame) and
    `sf_inputNN.ply` the same points in the camera frame, in metres.
    When grounding is active, `selected_object.json` carries the frame-qualified record.
    Returns the names that failed to write.
    """
    os.makedirs(folder, exist_ok=True)
    if (selected := state.get('selected_object')) is not None:
        with open(os.path.join(folder, 'selected_object.json'), 'w', encoding='utf-8') as file:
            json.dump(selected.to_dict(), file, sort_keys=True, allow_nan=False)
            file.write('\n')
    _, failed = write_capture(folder, state, plane_clearance, palette)
    write_snapshot(folder, state['points'], state['ids'], state['plane'], min_points)
    labels, results = state['labels'], state['results']
    np.savez(os.path.join(folder, 'superquadrics.npz'),
             records=superquadric_records(labels, results),
             frame_number=state['frame_number'], timestamp_ms=state['timestamp'])
    for label, result in zip(labels, results):
        if len(result['scale']):
            vertices, faces = world_mesh(result, mesh_resolution)
            write_mesh_ply(os.path.join(folder, f'sq_obj{label:02d}.ply'), vertices, faces,
                           label_rgb(palette, label))
    for label, network_input in zip(labels, state.get('sf_inputs', [])):
        np.savez(os.path.join(folder, f'sf_input{label:02d}.npz'), **network_input,
                 frame_number=state['frame_number'], timestamp_ms=state['timestamp'])
        write_ply(os.path.join(folder, f'sf_input{label:02d}.ply'), input_to_camera(network_input))
    return failed
