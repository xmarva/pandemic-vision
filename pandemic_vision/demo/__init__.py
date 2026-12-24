"""Builds a dashboard without cameras and model weights.

The frames were taken by a real shop camera. Boxes found earlier replace the neural
networks, everything after the networks is the real pipeline. The hourly numbers are random.
"""

import json
import random
import shutil
import sys
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from ..analyzer import SEARCH_PADDING, Analyzer, FrameResult
from ..config import Config
from ..overlay import draw
from ..recorder import Recorder

SCENES = Path(__file__).parent
DAY = datetime(2020, 6, 17)  # the date on the frames
MARKER = ".demo"  # only folders with this file are overwritten
OPEN, CLOSE = 8, 22
RUSH = {12: 1.5, 13: 1.3, 17: 1.4, 18: 1.9, 19: 1.7, 8: 0.5, 21: 0.6}


def scene_analyzer(people):
    """An analyzer whose detectors return the known contents of a frame."""
    person_boxes = np.array([[*person["box"], 1.0] for person in people])
    # On the first frame people are examined in the order they were detected in
    face_queue = iter(people)
    mask_queue = iter([person["mask"] for person in people if person["face"]])

    def detect_faces(crop):
        person = next(face_queue)
        if not person["face"]:
            return np.empty((0, 5))
        left, top = (max(side - SEARCH_PADDING, 0) for side in person["box"][:2])
        x1, y1, x2, y2 = person["face"]
        return np.array([[x1 - left, y1 - top, x2 - left, y2 - top, 1.0]])

    config = replace(Config(), homography=SCENES / "homography.txt")
    return Analyzer("all", config, lambda frame: person_boxes, detect_faces, lambda face: next(mask_queue))


def simulate_day(day, rng):
    """Random counters for every opening hour of a day."""
    pace = rng.uniform(0.85, 1.15) * (1.25 if day.weekday() >= 4 else 1)
    for hour in range(OPEN, CLOSE):
        people = max(round(rng.gauss(13, 2.5) * pace * RUSH.get(hour, 1)), 2)
        faces = round(people * rng.uniform(0.85, 1))
        no_mask = sum(rng.random() < 0.15 for _ in range(faces))
        violations = sum(rng.random() < 0.3 for _ in range(people))
        yield (
            day.replace(hour=hour, minute=59),
            FrameResult(
                new_people=people, new_with_mask=faces - no_mask, new_no_mask=no_mask, new_violations=violations
            ),
        )


def build_demo(output):
    """Fill `output` with two simulated weeks that end on the day of the frames."""
    output = Path(output)
    if output.exists():
        if not (output / MARKER).exists():
            sys.exit(f"{output} already exists and is not a demo, choose another folder with --output")
        shutil.rmtree(output)
    recorder = Recorder(output, interval=0, source="Demo shop", simulated=True)
    (output / MARKER).touch()

    rng = random.Random(7)
    scenes = json.loads((SCENES / "scenes.json").read_text())
    for days_ago in range(13, -1, -1):
        for time, result in simulate_day(DAY - timedelta(days=days_ago), rng):
            recorder.add(result, None, time)

    for name, scene in scenes.items():
        frame = cv2.imread(str(SCENES / f"{name}.jpg"))
        result = scene_analyzer(scene["people"])(frame)
        taken = datetime.combine(DAY, datetime.strptime(scene["time"], "%H:%M:%S").time())
        recorder.screenshots[name] = draw(frame, result), taken
    recorder.save(DAY.replace(hour=CLOSE - 1, minute=59))
