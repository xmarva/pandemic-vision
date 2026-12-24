"""Distances between people on the floor plane."""

from itertools import combinations
from pathlib import Path

import cv2
import numpy as np


def load_homography(path):
    """Fit the camera-to-floor transform from pairs of matching points.

    The file has two sections. Lines starting with "original" and "homo" open the
    list of image points and the list of floor points, each point is "x, y".
    """
    sections = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(("original", "homo")):
            sections.append([])
        else:
            sections[-1].append([float(value) for value in line.split(",")])

    image_points, floor_points = (np.array(section) for section in sections)
    matrix, _ = cv2.findHomography(image_points, floor_points)
    return matrix


def floor_points(boxes, homography):
    """Project the bottom center of every x1, y1, x2, y2 box onto the floor plane."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    feet = np.column_stack(((boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3], np.ones(len(boxes))))
    projected = feet @ homography.T
    return projected[:, :2] / projected[:, 2:]


def close_pairs(points, min_distance):
    """Index pairs of points that are not farther apart than min_distance."""
    return [
        (first, second)
        for first, second in combinations(range(len(points)), 2)
        if np.linalg.norm(points[first] - points[second]) <= min_distance
    ]
