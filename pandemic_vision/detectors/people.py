import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.ops import nms
from torchvision.transforms import functional as TF

from ..models.darknet import Darknet

PERSON = 0  # COCO class index
GRAY = (128, 128, 128)


def letterbox(image, size):
    """Fit a PIL image into a gray square. Returns the square, the scale and the offsets."""
    scale = size / max(image.size)
    width, height = (round(side * scale) for side in image.size)
    left, top = (size - width) // 2, (size - height) // 2
    square = Image.new("RGB", (size, size), GRAY)
    square.paste(TF.resize(image, [height, width]), (left, top))
    return square, scale, (left, top)


class PersonDetector:
    """YOLOv3 trained on COCO, only the "person" class is kept."""

    def __init__(self, config, device):
        self.config = config
        self.device = device
        self.model = Darknet(config.yolo_config)
        self.model.load_darknet_weights(config.yolo_weights)
        self.model.to(device).eval()

    @torch.inference_mode()
    def __call__(self, frame):
        """Return people in a BGR frame as an (N, 5) array: x1, y1, x2, y2, confidence."""
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        square, scale, (left, top) = letterbox(image, self.config.person_image_size)
        found = self.model(TF.to_tensor(square).unsqueeze(0).to(self.device))[0].cpu()

        found = found[found[:, 4] >= self.config.person_confidence]
        found = found[found[:, 5:].argmax(dim=1) == PERSON]
        center, half = found[:, :2], found[:, 2:4] / 2
        boxes = torch.cat((center - half, center + half), dim=1)
        keep = nms(boxes, found[:, 4], self.config.person_nms_iou)

        boxes = (boxes[keep] - torch.tensor([left, top, left, top])) / scale
        return torch.cat((boxes, found[keep, 4:5]), dim=1).numpy().astype(np.float64)
