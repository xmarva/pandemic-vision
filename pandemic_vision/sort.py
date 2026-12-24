"""
SORT: A Simple, Online and Realtime Tracker
Copyright (C) 2016 Alex Bewley alex@dynamicdetection.com

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <http://www.gnu.org/licenses/>.

Modified for Pandemic Vision, December 2026: SciPy replaces the assignment helper
that scikit-learn removed, IoU is vectorized, every tracker counts its own IDs.
"""

import numpy as np
from filterpy.kalman import KalmanFilter
from scipy.optimize import linear_sum_assignment


def iou_matrix(first, second):
    """IoU of every x1, y1, x2, y2 box in `first` with every box in `second`."""
    first, second = first[:, None, :4], second[None, :, :4]
    top_left = np.maximum(first[..., :2], second[..., :2])
    bottom_right = np.minimum(first[..., 2:], second[..., 2:])
    overlap = np.clip(bottom_right - top_left, 0, None).prod(axis=-1)
    areas = (first[..., 2:] - first[..., :2]).prod(axis=-1) + (second[..., 2:] - second[..., :2]).prod(axis=-1)
    return overlap / (areas - overlap)


def box_to_state(box):
    """x1, y1, x2, y2 -> center x, center y, area, aspect ratio."""
    width, height = box[2] - box[0], box[3] - box[1]
    return np.array([[box[0] + width / 2], [box[1] + height / 2], [width * height], [width / height]])


def state_to_box(state):
    """Center x, center y, area, aspect ratio -> x1, y1, x2, y2."""
    x, y, area, ratio = state[:4, 0]
    width = np.sqrt(area * ratio)
    height = area / width
    return np.array([x - width / 2, y - height / 2, x + width / 2, y + height / 2])


class KalmanBoxTracker:
    """Constant velocity model of a single box."""

    def __init__(self, box, track_id):
        self.id = track_id
        self.kf = KalmanFilter(dim_x=7, dim_z=4)
        self.kf.F = np.eye(7)
        self.kf.F[[0, 1, 2], [4, 5, 6]] = 1
        self.kf.H = np.eye(4, 7)
        self.kf.R[2:, 2:] *= 10.0
        self.kf.P[4:, 4:] *= 1000.0  # the initial velocity is unknown
        self.kf.P *= 10.0
        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01
        self.kf.x[:4] = box_to_state(box)
        self.time_since_update = 0
        self.hit_streak = 0

    def update(self, box):
        self.time_since_update = 0
        self.hit_streak += 1
        self.kf.update(box_to_state(box))

    def predict(self):
        if self.kf.x[6, 0] + self.kf.x[2, 0] <= 0:
            self.kf.x[6] = 0.0
        self.kf.predict()
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        return self.box

    @property
    def box(self):
        with np.errstate(invalid="ignore"):
            return state_to_box(self.kf.x)


class Sort:
    def __init__(self, max_age=1, min_hits=3, iou_threshold=0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers = []
        self.frame_count = 0
        self.next_id = 1

    def update(self, detections):
        """Match detections with known tracks.

        Must be called for every frame, also when nothing was detected.

        detections: (N, 4 or more) array, the first columns are x1, y1, x2, y2.
        Returns an (M, 5) array of confirmed tracks: x1, y1, x2, y2, ID.
        """
        self.frame_count += 1
        detections = np.asarray(detections, dtype=np.float64)

        predictions = [tracker.predict() for tracker in self.trackers]
        valid = [not np.isnan(box).any() for box in predictions]
        self.trackers = [tracker for tracker, ok in zip(self.trackers, valid) if ok]
        predictions = [box for box, ok in zip(predictions, valid) if ok]

        unmatched = set(range(len(detections)))
        if self.trackers and len(detections):
            iou = iou_matrix(detections, np.array(predictions))
            for row, column in zip(*linear_sum_assignment(iou, maximize=True)):
                if iou[row, column] >= self.iou_threshold:
                    self.trackers[column].update(detections[row])
                    unmatched.discard(row)
        for row in sorted(unmatched):
            self.trackers.append(KalmanBoxTracker(detections[row], self.next_id))
            self.next_id += 1

        warming_up = self.frame_count <= self.min_hits
        confirmed = [
            [*tracker.box, tracker.id]
            for tracker in self.trackers
            if tracker.time_since_update == 0 and (warming_up or tracker.hit_streak >= self.min_hits)
        ]
        self.trackers = [tracker for tracker in self.trackers if tracker.time_since_update <= self.max_age]
        return np.array(confirmed).reshape(-1, 5)
