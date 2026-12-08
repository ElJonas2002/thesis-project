"""Frame-qualified geometry for the single-target grounding bridge."""
import json
import math
from dataclasses import asdict, dataclass, fields, replace
from enum import Enum
from typing import ClassVar, Iterable

import numpy as np

from dsqvla.decomposition.sq_records import SUPERQUADRIC_DTYPE, SUPERQUADRIC_FIELDS

SCHEMA_VERSION = 1
FRAME = 'camera_color_optical'
UNITS = {'length': 'm', 'angle': 'rad', 'curvature': '1/m'}
Box = tuple[int, int, int, int]


class Validity(str, Enum):
    VALID = 'VALID'
    STALE = 'STALE'
    FIT_FAILED = 'FIT_FAILED'
    EMPTY_MASK = 'EMPTY_MASK'
    INVALID_DEPTH = 'INVALID_DEPTH'
    TOO_FEW_POINTS = 'TOO_FEW_POINTS'
    NO_PRIMITIVES = 'NO_PRIMITIVES'
    AMBIGUOUS = 'AMBIGUOUS'
    INVALIDATED = 'INVALIDATED'
    LATE_RESPONSE = 'LATE_RESPONSE'


@dataclass(frozen=True)
class ObservationRef:
    observation_id: int
    frame_number: int
    timestamp_ms: float
    host_monotonic_s: float
    host_wall_s: float
    run_id: str
    source: str
    source_path: str | None
    calibration_version: str

    def __post_init__(self):
        if (self.observation_id < 0 or self.frame_number < 0
                or not all(map(math.isfinite, (self.timestamp_ms, self.host_monotonic_s,
                                               self.host_wall_s)))):
            raise ValueError('Observation IDs and timestamps must be valid')
        if self.source not in ('live', 'bag') or (self.source == 'bag') != bool(self.source_path):
            raise ValueError('An observation must name a live source or a recording path')


def _empty_primitives():
    return np.empty(0, dtype=SUPERQUADRIC_DTYPE)


@dataclass(frozen=True, eq=False)
class SelectedObjectRecord:
    """A snapshot; call qualified() or is_actionable() with the current clock before use."""

    schema_version: ClassVar[int] = SCHEMA_VERSION
    frame: ClassVar[str] = FRAME
    task_id: str
    action_id: str
    target_id: str
    request_id: str
    prompt_version: int
    observation: ObservationRef
    box_xyxy_px: Box | None
    instance_label: int | None
    mask_area_px: int
    n_points: int
    primitives: np.ndarray
    sq_observation_id: int | None
    validity: Validity
    reason: str

    def __post_init__(self):
        rows = self.primitives
        if self.box_xyxy_px is not None:
            box = self.box_xyxy_px
            if (len(box) != 4 or not all(type(v) is int for v in box)
                    or not (0 <= box[0] < box[2] and 0 <= box[1] < box[3])):
                raise ValueError('Record box must be ordered non-negative integer pixel bounds')
        if rows.dtype != SUPERQUADRIC_DTYPE or rows.ndim != 1:
            raise ValueError('Primitives must be one-dimensional SUPERQUADRIC_DTYPE records')
        if not all(np.isfinite(rows[name]).all() for name in SUPERQUADRIC_FIELDS):
            raise ValueError('Primitives contain non-finite parameters')
        if len(rows) and (self.instance_label is None
                          or not np.all(rows['instance'] == self.instance_label)):
            raise ValueError('Primitives do not belong to the selected frame-local instance')
        if self.validity == Validity.VALID:
            if not len(rows) or self.box_xyxy_px is None:
                raise ValueError('VALID requires a box and at least one primitive')
        elif len(rows) or not self.reason:
            raise ValueError('A withheld record requires a reason and cannot carry primitives')
        object.__setattr__(self, 'primitives', np.frombuffer(rows.tobytes(), SUPERQUADRIC_DTYPE))

    def qualified(self, *, now_monotonic_s: float, prompt_version: int,
                  max_age_s: float) -> 'SelectedObjectRecord':
        if self.validity != Validity.VALID:
            return self
        if self.prompt_version != prompt_version:
            return self.withheld(Validity.INVALIDATED, 'Prompt version changed')
        if self.sq_observation_id != self.observation.observation_id:
            return self.withheld(Validity.STALE, 'Fit belongs to another observation')
        age = now_monotonic_s - self.observation.host_monotonic_s
        if not 0 <= age <= max_age_s:
            return self.withheld(Validity.STALE, 'Observation outside the host-receive age limit')
        return self

    def is_actionable(self, *, now_monotonic_s: float, prompt_version: int,
                      max_age_s: float) -> bool:
        return self.qualified(now_monotonic_s=now_monotonic_s, prompt_version=prompt_version,
                              max_age_s=max_age_s).validity == Validity.VALID

    def withheld(self, validity: Validity, reason: str) -> 'SelectedObjectRecord':
        return replace(self, validity=validity, reason=reason, primitives=_empty_primitives())

    def to_dict(self) -> dict:
        return self._to_dict(self.primitives)

    def _to_dict(self, rows, precision=None) -> dict:
        return {
            'schema_version': SCHEMA_VERSION, 'frame': FRAME, 'units': dict(UNITS),
            'task_id': self.task_id, 'action_id': self.action_id, 'target_id': self.target_id,
            'request_id': self.request_id, 'prompt_version': self.prompt_version,
            'observation': asdict(self.observation),
            'box_xyxy_px': list(self.box_xyxy_px) if self.box_xyxy_px is not None else None,
            'instance_label': self.instance_label, 'instance_label_scope': 'frame_local',
            'mask_area_px': self.mask_area_px, 'n_points': self.n_points,
            'primitives': [
                {name: (float(row[name]) if precision is None else round(float(row[name]), precision))
                 for name in SUPERQUADRIC_FIELDS} | {'instance': int(row['instance'])}
                for row in rows
            ],
            'sq_observation_id': self.sq_observation_id, 'validity': self.validity.value,
            'reason': self.reason,
        }

    @classmethod
    def from_dict(cls, data: dict) -> 'SelectedObjectRecord':
        if (data['schema_version'] != SCHEMA_VERSION or data['frame'] != FRAME
                or data['units'] != UNITS or data['instance_label_scope'] != 'frame_local'):
            raise ValueError('Unsupported selected-object schema, frame, units or instance scope')
        values = {field.name: data[field.name] for field in fields(cls)}
        values['observation'] = ObservationRef(**data['observation'])
        box = data['box_xyxy_px']
        values['box_xyxy_px'] = tuple(box) if box is not None else None
        values['validity'] = Validity(data['validity'])
        values['primitives'] = np.array(
            [tuple(row[name] for name in SUPERQUADRIC_DTYPE.names) for row in data['primitives']],
            dtype=SUPERQUADRIC_DTYPE)
        return cls(**values)


def scene_summary(observation: ObservationRef, records: Iterable[SelectedObjectRecord], *,
                  now_monotonic_s: float, prompt_version: int, max_age_s: float,
                  max_objects: int = 8, max_primitives_per_object: int = 16) -> str:
    """Deterministic bounded scene JSON; all primitive parameters use three decimal places."""
    if max_objects < 0 or max_primitives_per_object < 1:
        raise ValueError('Scene summary needs a non-negative object cap and a positive primitive cap')
    objects = []
    ordered = sorted(records, key=lambda r: (r.target_id, r.request_id, r.observation.observation_id))
    for record in ordered[:max_objects]:
        record = record.qualified(now_monotonic_s=now_monotonic_s, prompt_version=prompt_version,
                                  max_age_s=max_age_s)
        if record.validity == Validity.VALID and record.observation != observation:
            record = record.withheld(Validity.STALE, 'Record is not from the summarized observation')
        objects.append(record._to_dict(record.primitives[:max_primitives_per_object], precision=3))
    return json.dumps({'schema_version': SCHEMA_VERSION, 'frame': FRAME, 'units': UNITS,
                       'observation': asdict(observation), 'objects': objects},
                      sort_keys=True, allow_nan=False)
