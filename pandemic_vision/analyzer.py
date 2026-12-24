"""Turns detections into tracked people and rule violations."""

from dataclasses import dataclass, field

import numpy as np

from .distance import close_pairs, floor_points, load_homography
from .sort import Sort

MODES = ("masks", "dist", "all")
SEARCH_PADDING = 5  # faces are searched in a slightly larger area than the person box


@dataclass
class Person:
    id: int
    box: tuple  # x1, y1, x2, y2
    face: tuple | None = None
    has_mask: bool | None = None  # None: the face was not visible
    too_close: bool = False


@dataclass
class FrameResult:
    people: list[Person] = field(default_factory=list)
    close_pairs: list[tuple[Person, Person]] = field(default_factory=list)

    # Everything below counts each person and each pair only once per video
    new_people: int = 0
    new_with_mask: int = 0
    new_no_mask: int = 0
    new_violations: int = 0


class Analyzer:
    """Runs the detectors a mode needs and remembers who was already counted.

    detect_people(frame) and detect_faces(image) return (N, 5) arrays of
    x1, y1, x2, y2, confidence. wears_mask(face) returns a bool.
    """

    def __init__(self, mode, config, detect_people=None, detect_faces=None, wears_mask=None):
        if mode not in MODES:
            raise ValueError(f"Unknown mode {mode!r}, expected one of {MODES}")
        self.mode = mode
        self.config = config
        self.detect_people = detect_people
        self.detect_faces = detect_faces
        self.wears_mask = wears_mask
        self.tracker = Sort(config.track_max_age, config.track_min_hits)
        self.homography = load_homography(config.homography) if mode != "masks" else None
        self.seen_people = set()
        self.seen_faces = set()
        self.seen_pairs = set()

    def __call__(self, frame):
        # Without the person detector faces are tracked instead of whole people
        detect = self.detect_faces if self.mode == "masks" else self.detect_people
        tracks = self.tracker.update(detect(frame))
        result = FrameResult([Person(int(track[4]), clip_box(track[:4], frame)) for track in tracks])

        if self.mode != "masks":
            self._check_distance(result)
        if self.mode != "dist":
            self._check_masks(frame, result)

        result.new_people = self._count_new(self.seen_people, {person.id for person in result.people})
        return result

    @staticmethod
    def _count_new(seen, current):
        new = current - seen
        seen |= new
        return len(new)

    def _check_distance(self, result):
        points = floor_points([person.box for person in result.people], self.homography)
        for first, second in close_pairs(points, self.config.min_distance):
            pair = result.people[first], result.people[second]
            pair[0].too_close = pair[1].too_close = True
            result.close_pairs.append(pair)
        ids = {tuple(sorted((first.id, second.id))) for first, second in result.close_pairs}
        result.new_violations = self._count_new(self.seen_pairs, ids)

    def _check_masks(self, frame, result):
        for person in result.people:
            person.face = person.box if self.mode == "masks" else self._find_face(frame, person.box)
            if person.face is None:
                continue
            x1, y1, x2, y2 = person.face = clip_box(person.face, frame, self.config.face_padding)
            if x2 <= x1 or y2 <= y1:
                person.face = None
                continue
            if self.mode == "masks":
                person.box = person.face
            person.has_mask = self.wears_mask(frame[y1:y2, x1:x2])
            if person.id not in self.seen_faces:
                self.seen_faces.add(person.id)
                if person.has_mask:
                    result.new_with_mask += 1
                else:
                    result.new_no_mask += 1

    def _find_face(self, frame, box):
        """The most confident face inside a person box, in frame coordinates."""
        x1, y1, x2, y2 = clip_box(box, frame, SEARCH_PADDING)
        if x2 <= x1 or y2 <= y1:
            return None
        faces = self.detect_faces(frame[y1:y2, x1:x2])
        return faces[0, :4] + np.array([x1, y1, x1, y1]) if len(faces) else None


def clip_box(box, frame, padding=0):
    """Grow a box by `padding` pixels and keep it inside the frame."""
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = (round(float(value)) for value in box)
    return (
        min(max(x1 - padding, 0), width),
        min(max(y1 - padding, 0), height),
        min(max(x2 + padding, 0), width),
        min(max(y2 + padding, 0), height),
    )
