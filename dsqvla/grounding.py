"""
Box-to-instance binding: a box source (fixed box or VLM) selects one FastSAM instance.
"""
from dataclasses import dataclass
from math import isfinite
from typing import Callable, Iterable, Protocol, Sequence

import numpy as np

from dsqvla.decomposition.scene_records import Box, ObservationRef, SelectedObjectRecord, Validity
from dsqvla.decomposition.sq_records import SUPERQUADRIC_DTYPE, superquadric_records


@dataclass(frozen=True)
class BoxRequest:
    request_id: str
    prompt_version: int
    observation: ObservationRef
    task_id: str
    action_id: str
    target_id: str


@dataclass(frozen=True)
class BoxResponse:
    request_id: str
    prompt_version: int
    observation_id: int
    box_xyxy_px: Sequence[float]
    error: str | None = None  # why no box was found (e.g. VLM saw no or several matches)


class BoxSource(Protocol):
    """Non-blocking submit/poll pair. Only one request may remain outstanding."""

    def submit(self, request: BoxRequest, color: np.ndarray) -> None: ...

    def poll(self) -> BoxResponse | None: ...


class FixedBoxSource:
    def __init__(self, box_xyxy_px: Sequence[float]):
        self.box = tuple(box_xyxy_px)
        self._response: BoxResponse | None = None

    def submit(self, request: BoxRequest, color: np.ndarray) -> None:
        if self._response is not None:
            raise RuntimeError('A fixed box response is already pending')
        self._response = BoxResponse(request.request_id, request.prompt_version,
                                     request.observation.observation_id, self.box)

    def poll(self) -> BoxResponse | None:
        response, self._response = self._response, None
        return response


CheckBoxes = Callable[[Iterable[Sequence[float]]], list[list[int]]]


def _checked_box(raw_box: Sequence[float], shape: tuple[int, ...], min_box_px: int,
                 check_bboxes: CheckBoxes) -> Box:
    values = tuple(map(float, raw_box))
    if len(values) != 4 or not all(map(isfinite, values)):
        raise ValueError('Box needs four finite coordinates')
    h, w = shape[:2]
    if any(not 0 <= v <= bound for v, bound in zip(values, (w, h, w, h))):
        raise ValueError(f'Box lies outside the {w}x{h} color image')
    (x1, y1, x2, y2), = check_bboxes([values])
    if min(x2 - x1, y2 - y1) < min_box_px:
        raise ValueError(f'Box is smaller than {min_box_px} px')
    return x1, y1, x2, y2


def select_instance(masks: np.ndarray, box: Box, margin: float
                    ) -> tuple[int | None, Validity | None, str]:
    """Apply a single box to FastSAM's table-filtered candidates before top-one reduction."""
    x1, y1, x2, y2 = box
    area = np.count_nonzero(masks, axis=(1, 2))
    intersection = np.count_nonzero(masks[:, y1:y2, x1:x2], axis=(1, 2))
    scores = intersection / (area + (x2 - x1) * (y2 - y1) - intersection)
    if not len(scores) or scores.max() <= 0:
        return None, Validity.EMPTY_MASK, 'No table-filtered mask overlaps the box'
    best = int(scores.argmax())
    rivals = (scores > 0) & (scores[best] - scores <= margin)
    if np.count_nonzero(rivals) > 1:
        return None, Validity.AMBIGUOUS, 'Multiple masks are within the box IoU margin'
    return best + 1, None, ''


def _fit_outcome(label: int | None, n_points: int, min_points: int, fit_status: Validity | None,
                 fit_is_current: bool, labels: list[int], results: list[dict[str, np.ndarray]]
                 ) -> tuple[Validity, str, np.ndarray]:
    """Status, reason and primitives of an unambiguous target with usable depth."""
    no_primitives = np.empty(0, SUPERQUADRIC_DTYPE)
    if label is None:
        return Validity.EMPTY_MASK, 'No associated mask', no_primitives
    if n_points < min_points:
        return Validity.TOO_FEW_POINTS, f'{n_points} points, need {min_points}', no_primitives
    if fit_status is not None:
        return fit_status, 'No successful SuperFlex fit for this frame', no_primitives
    if not fit_is_current:
        return Validity.STALE, 'Fit belongs to another observation', no_primitives
    if label not in labels:
        return Validity.NO_PRIMITIVES, 'Target was not fitted', no_primitives
    primitives = superquadric_records([label], [results[labels.index(label)]])
    if not len(primitives):
        return Validity.NO_PRIMITIVES, 'Fit returned no primitives', no_primitives
    return Validity.VALID, '', primitives


class GroundingBridge:
    def __init__(self, check_bboxes: CheckBoxes, log: Callable[[str], None], *,
                 max_observation_age_s: float = 1.0, max_response_age_s: float | None = None,
                 min_box_px: int = 8, ambiguity_iou_margin: float = 0.05):
        if max_response_age_s is None:
            max_response_age_s = max_observation_age_s
        if (not isfinite(max_observation_age_s) or max_observation_age_s <= 0
                or not isfinite(max_response_age_s) or max_response_age_s <= 0
                or not isinstance(min_box_px, int) or min_box_px < 1
                or not 0 <= ambiguity_iou_margin <= 1):
            raise ValueError('Invalid grounding age, box size or IoU margin')
        self.max_observation_age_s = max_observation_age_s
        self.max_response_age_s = max_response_age_s
        self.min_box_px = min_box_px
        self.ambiguity_iou_margin = ambiguity_iou_margin
        self._check_bboxes, self._log = check_bboxes, log
        self.prompt_version = 0
        self._source: BoxSource | None = None
        self._pending: tuple[BoxSource, BoxRequest] | None = None
        self._request: BoxRequest | None = None
        self._record: SelectedObjectRecord | None = None
        self._box: Box | None = None
        self._box_error: str | None = None
        self._observation: ObservationRef | None = None
        self._invalidated_through = -1
        self._request_count = 0

    @property
    def active(self) -> bool:
        return self._source is not None

    def set_source(self, source: BoxSource | None, task_id: str, action_id: str) -> None:
        self.invalidate('Prompt changed')
        self._source = source
        self._task_id, self._action_id = task_id, action_id
        self._target_id = f'{task_id}/target-{self.prompt_version}'

    def invalidate(self, reason: str) -> None:
        # Also revoke snapshots held by a caller, not just the record held by the bridge.
        self.prompt_version += 1
        if self._observation is not None:
            self._invalidated_through = self._observation.observation_id
        self._request, self._box, self._box_error = None, None, None
        if self._record is not None:
            self._record = self._record.withheld(Validity.INVALIDATED, reason)

    def current_record(self, now_monotonic_s: float) -> SelectedObjectRecord | None:
        if self._record is None:
            return None
        return self._record.qualified(now_monotonic_s=now_monotonic_s,
                                      prompt_version=self.prompt_version,
                                      max_age_s=self.max_observation_age_s)

    def begin_frame(self, observation: ObservationRef, color: np.ndarray,
                    now_monotonic_s: float) -> Box | None:
        """The checked target box for this frame, or None while there is none to use."""
        if not self._advance_observation(observation):
            return None
        self._submit_if_idle(observation, color)
        if self._pending is not None and not self._receive_box(observation, color, now_monotonic_s):
            return None
        if self._box_error is not None and self._request is not None:
            self._write_record(self._request, observation, Validity.INVALIDATED, self._box_error)
        return self._box

    def _advance_observation(self, observation: ObservationRef) -> bool:
        """Accept the next observation; False when an invalidated one is shown again."""
        previous = self._observation
        if previous is not None and (observation.run_id != previous.run_id
                                     or observation.observation_id < previous.observation_id):
            raise ValueError('Observations must advance within the same run')
        if previous == observation and observation.observation_id <= self._invalidated_through:
            return False
        if previous is not None and observation.observation_id == previous.observation_id:
            raise ValueError('Observation ID reused for a different frame')
        self._observation = observation
        self._record = None
        return True

    def _submit_if_idle(self, observation: ObservationRef, color: np.ndarray) -> None:
        """Ask the source for a box when it has none pending and none was accepted yet."""
        if self._pending is not None or self._source is None or self._request is not None:
            return
        self._request_count += 1
        request = BoxRequest(f'request-{self._request_count}', self.prompt_version, observation,
                             self._task_id, self._action_id, self._target_id)
        self._source.submit(request, color)
        self._request = request
        self._pending = self._source, request

    def _receive_box(self, observation: ObservationRef, color: np.ndarray,
                     now_monotonic_s: float) -> bool:
        """Poll the pending request; False when this frame must go without a box."""
        source, request = self._pending
        response = source.poll()
        if response is None:
            self._write_record(request, observation, Validity.INVALIDATED, 'Waiting for a box')
            return False
        if response.request_id == request.request_id:
            self._pending = None
        if not self._is_current(response, request, now_monotonic_s):
            reason = 'Box response expired or does not match the current request'
            self._log(f'{Validity.LATE_RESPONSE.value} {response.request_id}: {reason}')
            self._write_record(request, observation, Validity.LATE_RESPONSE, reason)
            if self._pending is None:
                self._request = None
            return False
        if response.error:
            self._box_error = response.error
            self._log(self._box_error)
            self._write_record(request, observation, Validity.INVALIDATED, self._box_error)
            return False
        try:
            self._box = _checked_box(response.box_xyxy_px, color.shape, self.min_box_px,
                                     self._check_bboxes)
        except (TypeError, ValueError) as error:
            self._box_error = f'Invalid box: {error}'
            self._log(self._box_error)
        return True

    def _is_current(self, response: BoxResponse, request: BoxRequest,
                    now_monotonic_s: float) -> bool:
        """Whether `response` answers the live request in time."""
        age = now_monotonic_s - request.observation.host_monotonic_s
        return (response.request_id == request.request_id
                and response.prompt_version == request.prompt_version
                and response.observation_id == request.observation.observation_id
                and request is self._request
                and response.observation_id > self._invalidated_through
                and 0 <= age <= self.max_response_age_s)

    def finish_frame(self, depth: np.ndarray, masks: np.ndarray, label: int | None,
                     selection: tuple[Validity | None, str], ids: np.ndarray, min_points: int,
                     fit_status: Validity | None, sq_observation_id: int | None,
                     labels: list[int], results: list[dict[str, np.ndarray]]) -> None:
        """Publish only geometry fitted for this observation and its associated mask."""
        request, observation, box = self._request, self._observation, self._box
        if request is None or observation is None or box is None:
            return
        status, reason = selection
        mask_area = n_points = 0
        primitives = np.empty(0, SUPERQUADRIC_DTYPE)
        x1, y1, x2, y2 = box
        depth_region = depth[y1:y2, x1:x2] if label is None else depth[masks[label - 1]]
        if label is not None:
            mask_area = len(depth_region)
            n_points = int(np.count_nonzero(ids == label))

        if status != Validity.AMBIGUOUS:
            if not np.any(np.isfinite(depth_region) & (depth_region > 0)):
                status, reason = Validity.INVALID_DEPTH, 'No usable depth in the target region'
            elif status is None:
                status, reason, primitives = _fit_outcome(
                    label, n_points, min_points, fit_status,
                    sq_observation_id == observation.observation_id, labels, results)

        self._write_record(request, observation, status, reason, box=box, label=label,
                           mask_area=mask_area, n_points=n_points, primitives=primitives,
                           sq_observation_id=sq_observation_id)

    def _write_record(self, request: BoxRequest, observation: ObservationRef, validity: Validity,
                      reason: str, *, box: Box | None = None, label: int | None = None,
                      mask_area: int = 0, n_points: int = 0, primitives: np.ndarray | None = None,
                      sq_observation_id: int | None = None) -> None:
        self._record = SelectedObjectRecord(
            request.task_id, request.action_id, request.target_id, request.request_id,
            request.prompt_version, observation, box, label, mask_area, n_points,
            np.empty(0, SUPERQUADRIC_DTYPE) if primitives is None else primitives,
            sq_observation_id, validity, reason)
