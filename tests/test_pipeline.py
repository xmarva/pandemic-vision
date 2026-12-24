"""Everything except the neural networks, which need downloaded weights."""

import csv
import json
from datetime import datetime, timedelta

import numpy as np
import pytest

from pandemic_vision.analyzer import Analyzer, FrameResult, Person, clip_box
from pandemic_vision.config import Config
from pandemic_vision.demo import build_demo
from pandemic_vision.distance import close_pairs, floor_points, load_homography
from pandemic_vision.overlay import draw
from pandemic_vision.recorder import Recorder
from pandemic_vision.sort import Sort

FRAME = np.zeros((480, 640, 3), np.uint8)
NOON = datetime(2026, 12, 23, 12, 0, 0)


def boxes(*items):
    return np.array([[*item, 0.9] for item in items], dtype=float).reshape(-1, 5)


def read_dashboard(output):
    text = (output / "data.js").read_text()
    return json.loads(text[text.index("(") + 1 : text.rindex(")")])


# Distance


def test_every_pair_is_compared():
    points = np.array([[0, 0], [500, 0], [510, 0], [1000, 0], [1010, 0]])
    assert close_pairs(points, 100) == [(1, 2), (3, 4)]


def test_homography_maps_calibration_points():
    matrix = load_homography(Config().homography)
    # The first calibration point is at the feet of this box
    assert floor_points([[422, 300, 442, 404]], matrix)[0] == pytest.approx([407, 376], abs=3)


# Tracking


def test_track_keeps_its_id_and_survives_a_gap():
    tracker = Sort(max_age=30, min_hits=1)
    first = tracker.update(boxes([100, 100, 150, 250]))[0, 4]
    for step in range(1, 5):
        tracker.update(boxes([100 + 3 * step, 100, 150 + 3 * step, 250]))
    assert len(tracker.update(boxes())) == 0
    assert tracker.update(boxes([118, 100, 168, 250]))[0, 4] == first


def test_lost_track_is_forgotten():
    tracker = Sort(max_age=2, min_hits=1)
    tracker.update(boxes([100, 100, 150, 250]))
    for _ in range(4):
        tracker.update(boxes())
    assert tracker.trackers == []


# Counting


def analyzer(mode="all", people=(), faces=(), mask=True):
    return Analyzer(mode, Config(), lambda _: boxes(*people), lambda _: boxes(*faces), lambda _: mask)


def test_people_and_pairs_are_counted_once():
    run = analyzer("dist", people=[[400, 300, 440, 404], [420, 300, 460, 404]])
    first, second = run(FRAME), run(FRAME)
    assert (first.new_people, first.new_violations) == (2, 1)
    assert (second.new_people, second.new_violations) == (0, 0)
    assert len(second.close_pairs) == 1


@pytest.mark.parametrize("mask", [True, False])
def test_mask_result_goes_to_the_right_counter(mask):
    result = analyzer(people=[[100, 100, 200, 400]], faces=[[30, 10, 60, 50]], mask=mask)(FRAME)
    assert (result.new_with_mask, result.new_no_mask) == (int(mask), int(not mask))
    assert result.people[0].has_mask is mask


def test_face_belongs_to_the_person_it_was_found_on():
    """Only the second person shows a face, the first one must stay unknown."""
    found = iter([boxes(), boxes([30, 10, 60, 50])])
    run = Analyzer(
        "all", Config(), lambda _: boxes([0, 50, 100, 400], [400, 50, 500, 400]), lambda _: next(found), lambda _: False
    )
    first, second = run(FRAME).people
    assert (first.has_mask, second.has_mask) == (None, False)
    # Crop origin (395, 45) + face corner - 10 px padding
    assert second.face[:2] == (415, 45)


def test_masks_mode_tracks_faces():
    run = analyzer("masks", faces=[[100, 100, 140, 150]], mask=False)
    assert (run(FRAME).new_no_mask, run(FRAME).new_no_mask) == (1, 0)


def test_box_outside_the_frame_is_clipped():
    assert clip_box((-20, 470, 700, 900), FRAME) == (0, 470, 640, 480)


def test_drawing_keeps_the_original_frame():
    person = Person(1, (0, 0, 60, 200), face=(20, 5, 40, 30), has_mask=False)
    annotated = draw(FRAME, FrameResult([person]))
    assert annotated.any() and not FRAME.any()


# Statistics


def test_statistics_are_saved_every_interval(tmp_path):
    recorder = Recorder(tmp_path, interval=10)
    person = Person(1, (0, 0, 10, 10), has_mask=False)
    for second in range(0, 25, 5):
        result = FrameResult([person], new_people=1, new_no_mask=1)
        recorder.add(result, FRAME, NOON + timedelta(seconds=second))

    with (tmp_path / "data" / "distance.csv").open() as file:
        assert [row["people"] for row in csv.DictReader(file)] == ["3", "2"]
    assert (tmp_path / "screenshots" / "no_mask.jpg").exists()
    assert not (tmp_path / "screenshots" / "distance.jpg").exists()


def test_history_survives_a_restart(tmp_path):
    for _ in range(2):
        recorder = Recorder(tmp_path)
        recorder.add(FrameResult(new_people=2, new_with_mask=1, new_no_mask=1), FRAME, NOON)
        recorder.save(NOON)
    hours = read_dashboard(tmp_path)["hours"]
    assert hours == [{"time": "2026-12-23T12:00", "with_mask": 2, "no_mask": 2, "people": 4, "violations": 0}]


def test_mode_writes_only_its_own_table(tmp_path):
    Recorder(tmp_path, mode="dist").save(NOON)
    assert [path.name for path in (tmp_path / "data").iterdir()] == ["distance.csv"]


def test_demo_builds_a_complete_dashboard(tmp_path):
    output = tmp_path / "demo"
    build_demo(output)
    build_demo(output)  # a demo may replace an older demo
    data = read_dashboard(output)
    assert data["simulated"] and set(data["screenshots"]) == {"no_mask", "distance"}
    assert data["hours"][-1]["time"] == "2020-06-17T21:00"
    assert {"index.html", "app.js", "style.css", "logo.svg"} <= {path.name for path in output.iterdir()}


def test_demo_does_not_overwrite_real_statistics(tmp_path):
    Recorder(tmp_path).save(NOON)
    with pytest.raises(SystemExit):
        build_demo(tmp_path)
    assert (tmp_path / "data" / "masks.csv").exists()
