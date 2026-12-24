"""All tunable parameters in one place."""

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Config:
    # Model files
    yolo_config: Path = ROOT / "configs" / "yolov3.cfg"
    yolo_weights: Path = ROOT / "weights" / "yolov3.weights"
    face_weights: Path = ROOT / "weights" / "resnet50.pth"
    mask_weights: Path = ROOT / "weights" / "mask_classifier.pt"

    # Person detection (YOLOv3)
    person_image_size: int = 608
    person_confidence: float = 0.5
    person_nms_iou: float = 0.3

    # Face detection (RetinaFace)
    face_confidence: float = 0.85
    face_nms_iou: float = 0.4
    face_padding: int = 10

    # Tracking (SORT)
    track_max_age: int = 30
    track_min_hits: int = 5

    # Social distance. The unit is whatever the homography maps to.
    homography: Path = ROOT / "configs" / "homography.txt"
    min_distance: float = 100.0

    # Only every n-th frame is analysed to keep up with the stream
    frame_stride: int = 3
