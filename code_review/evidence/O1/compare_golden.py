"""
Compare the saved frames of golden-replay runs.

Usage: python compare_golden.py <baseline run 1> <baseline run 2> <new run>

For every saved `frame_NNNNNN` the script compares object count, primitive count and every
superquadric parameter (`superquadrics.npz`), plus the selected-object status, label, mask
area and point count (`selected_object.json`). Run-to-run noise is measured between the two
baseline runs. The new run passes when, on every frame, its counts and selected-object fields
match a baseline run wherever the two baseline runs agree with each other, and when, for every
parameter, its difference from the closer baseline run is at most NOISE_FACTOR times the
largest difference between the two baseline runs. Two baseline runs give only a rough noise
estimate, hence the factor; it was fixed before the new code was run.
"""
import json
import sys
from pathlib import Path

import numpy as np

NOISE_FACTOR = 2.0
SELECTED_FIELDS = ('validity', 'instance_label', 'mask_area_px', 'n_points', 'box_xyxy_px')


def load_run(folder):
    frames = {}
    for frame in sorted(Path(folder).glob('frame_*')):
        with np.load(frame / 'superquadrics.npz') as data:
            records = data['records']
        selected = json.loads((frame / 'selected_object.json').read_text())
        frames[frame.name] = dict(
            records=records, objects=len(np.unique(records['instance'])), primitives=len(records),
            selected={key: selected[key] for key in SELECTED_FIELDS})
    return frames


def parameter_difference(a, b):
    """Largest absolute difference per field, or None when the primitive counts differ."""
    if a['primitives'] != b['primitives'] or a['objects'] != b['objects']:
        return None
    return {name: float(np.max(np.abs(a['records'][name] - b['records'][name]), initial=0.0))
            for name in a['records'].dtype.names}


def summarize(label, first, second):
    count_diffs = [name for name in first if (first[name]['objects'], first[name]['primitives'])
                   != (second[name]['objects'], second[name]['primitives'])]
    selected_diffs = [name for name in first if first[name]['selected'] != second[name]['selected']]
    largest = {}
    for name in first:
        diff = parameter_difference(first[name], second[name])
        for field, value in (diff or {}).items():
            largest[field] = max(largest.get(field, 0.0), value)
    print(f'{label}: {len(first)} frames; count differences on {len(count_diffs)} {count_diffs}; '
          f'selected-object differences on {len(selected_diffs)} {selected_diffs}')
    print(f'  largest parameter difference: {max(largest.values(), default=0.0):.3g} '
          + ' '.join(f'{k}={v:.2g}' for k, v in largest.items() if v))
    return count_diffs, selected_diffs, largest


def main(base1_dir, base2_dir, new_dir):
    base1, base2, new = load_run(base1_dir), load_run(base2_dir), load_run(new_dir)
    if not (base1.keys() == base2.keys() == new.keys()):
        sys.exit('FAIL: the runs saved different frames')
    print('Per frame (base1 / base2 / new): objects, primitives, selected validity')
    for name in base1:
        row = [f"{r[name]['objects']} obj {r[name]['primitives']} SQ {r[name]['selected']['validity']}"
               for r in (base1, base2, new)]
        print(f'  {name}: ' + ' | '.join(row))
    noise_counts, noise_selected, noise = summarize('Noise (base1 vs base2)', base1, base2)
    new_counts, new_selected, _ = summarize('Change (base1 vs new)', base1, new)
    summarize('Change (base2 vs new)', base2, new)
    change = {}
    for name in new:
        diffs = [d for d in (parameter_difference(b[name], new[name]) for b in (base1, base2)) if d]
        for field in diffs[0] if diffs else ():
            change[field] = max(change.get(field, 0.0), min(d[field] for d in diffs))
    unexplained = [name for name in new_counts if name not in noise_counts
                   and parameter_difference(base2[name], new[name]) is None]
    unexplained += [name for name in new_selected if name not in noise_selected
                    and base2[name]['selected'] != new[name]['selected']]
    above_noise = {f: v for f, v in change.items() if v > NOISE_FACTOR * noise.get(f, 0.0)}
    if unexplained or above_noise:
        sys.exit(f'FAIL: frames outside the baseline noise {unexplained}; fields above noise {above_noise}')
    print(f'PASS: on every saved frame the new run is within {NOISE_FACTOR:g}x the measured baseline noise.')


if __name__ == '__main__':
    main(*sys.argv[1:4])
