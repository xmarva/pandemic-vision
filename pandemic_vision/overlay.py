"""Draws the analysis result on top of a video frame."""

from functools import lru_cache

import cv2
import numpy as np
from PIL import ImageFont

# BGR. The same colors mean the same things on the dashboard (web/style.css).
OK = (160, 200, 0)
VIOLATION = (48, 114, 244)
NEUTRAL = (235, 235, 235)
INK = (24, 20, 18)


@lru_cache(maxsize=8)
def _font(size):
    return ImageFont.load_default(size)


@lru_cache(maxsize=512)
def _text_mask(text, size):
    """Render a line of text, returns its opacity as a (height, width, 1) array."""
    font = _font(size)
    ascent, descent = font.getmetrics()
    image = font.getmask(text, mode="L", anchor="ls")
    width = max(image.size[0], 1)
    mask = np.zeros((ascent + descent, width), np.float32)
    glyphs = np.asarray(image, np.float32).reshape(image.size[1], image.size[0]) / 255
    top = max(ascent + font.getbbox(text, anchor="ls")[1], 0)
    glyphs = glyphs[: mask.shape[0] - top]
    mask[top : top + glyphs.shape[0], : glyphs.shape[1]] = glyphs
    return mask[..., None]


def _blend(frame, x, y, mask, color):
    """Paint `color` through `mask`, whatever sticks out of the frame is cut off."""
    height, width = mask.shape[:2]
    left, top = max(x, 0), max(y, 0)
    right, bottom = min(x + width, frame.shape[1]), min(y + height, frame.shape[0])
    if left >= right or top >= bottom:
        return
    mask = mask[top - y : bottom - y, left - x : right - x]
    area = frame[top:bottom, left:right]
    area[:] = area * (1 - mask) + np.float32(color) * mask


def _label(frame, x, y, text, background, size):
    """Text on a rounded plate, (x, y) is its bottom left corner."""
    text_mask = _text_mask(text, size)
    pad_x, pad_y = round(size * 0.55), round(size * 0.18)
    height, width = text_mask.shape[0] + 2 * pad_y, text_mask.shape[1] + 2 * pad_x
    x = max(min(x, frame.shape[1] - width), 0)
    y = max(y - height, 0)

    plate = np.zeros((height, width), np.uint8)
    radius = round(size * 0.3)
    cv2.rectangle(plate, (radius, 0), (width - 1 - radius, height - 1), 255, -1)
    cv2.rectangle(plate, (0, radius), (width - 1, height - 1 - radius), 255, -1)
    for corner in ((radius, radius), (width - 1 - radius, radius)):
        cv2.circle(plate, corner, radius, 255, -1, cv2.LINE_AA)
        cv2.circle(plate, (corner[0], height - 1 - radius), radius, 255, -1, cv2.LINE_AA)
    _blend(frame, x, y, plate[..., None].astype(np.float32) / 255 * 0.94, background)
    _blend(frame, x + pad_x, y + pad_y, text_mask, INK)


def _corners(frame, box, color, thickness):
    """A light outline with accented corners."""
    x1, y1, x2, y2 = box
    outline = frame.copy()
    cv2.rectangle(outline, (x1, y1), (x2, y2), color, max(thickness // 2, 1), cv2.LINE_AA)
    cv2.addWeighted(outline, 0.75, frame, 0.25, 0, dst=frame)
    length = max(min(x2 - x1, y2 - y1) // 4, 4)
    for x, dx in ((x1, length), (x2, -length)):
        for y, dy in ((y1, length), (y2, -length)):
            cv2.line(frame, (x, y), (x + dx, y), color, thickness, cv2.LINE_AA)
            cv2.line(frame, (x, y), (x, y + dy), color, thickness, cv2.LINE_AA)


def _feet(person):
    x1, _, x2, y2 = person.box
    return (x1 + x2) // 2, y2


def _problems(person):
    problems = []
    if person.has_mask is False:
        problems.append("No mask")
    if person.too_close:
        problems.append("Too close")
    return problems


def draw(frame, result):
    """Return a copy of the frame with people, faces and violations marked."""
    canvas = frame.copy()
    unit = max(min(frame.shape[:2]) / 720, 0.5)
    thickness = max(round(3 * unit), 2)
    text_size = max(round(24 * unit), 13)

    for first, second in result.close_pairs:
        cv2.line(canvas, _feet(first), _feet(second), VIOLATION, thickness, cv2.LINE_AA)
        for person in (first, second):
            cv2.circle(canvas, _feet(person), thickness * 2, VIOLATION, -1, cv2.LINE_AA)

    for person in result.people:
        _corners(canvas, person.box, VIOLATION if _problems(person) else OK, thickness)
        if person.face and person.face != person.box:  # in the masks mode the face is the box
            face_color = OK if person.has_mask else VIOLATION
            cv2.rectangle(canvas, person.face[:2], person.face[2:], face_color, max(thickness // 2, 1), cv2.LINE_AA)

    # Labels go last so that no box crosses the text
    for person in result.people:
        problems = _problems(person)
        text = "  ".join([f"#{person.id}", *(problems or ["OK"])])
        _label(canvas, person.box[0], person.box[1] - thickness, text, VIOLATION if problems else OK, text_size)
    return canvas


def draw_totals(canvas, people, violations):
    """Running totals in the corner of the live window."""
    size = max(round(22 * min(canvas.shape[:2]) / 720), 13)
    _label(canvas, size, size * 3, f"People {people}   Violations {violations}", NEUTRAL, size)
    return canvas
