import numpy as np
import torch
from torchvision.ops import nms

from ..models.retinaface import RetinaFace, decode_boxes, prior_boxes

MEAN_BGR = (104, 117, 123)


class FaceDetector:
    """RetinaFace. Works on a whole frame or on a crop with a single person."""

    def __init__(self, config, device):
        self.config = config
        self.device = device
        self.model = RetinaFace()
        self.model.load_checkpoint(config.face_weights)
        self.model.to(device).eval()

    @torch.inference_mode()
    def __call__(self, image):
        """Return faces in a BGR image as an (N, 5) array, the most confident first."""
        height, width = image.shape[:2]
        pixels = (image.astype(np.float32) - np.float32(MEAN_BGR)).transpose(2, 0, 1)
        offsets, scores = self.model(torch.from_numpy(pixels).unsqueeze(0).to(self.device))

        offsets, scores = offsets[0].cpu(), scores[0].cpu()
        confident = scores >= self.config.face_confidence
        boxes = decode_boxes(offsets[confident], prior_boxes(height, width)[confident])
        boxes = boxes * torch.tensor([width, height, width, height])
        scores = scores[confident]
        keep = nms(boxes, scores, self.config.face_nms_iou)
        return torch.cat((boxes[keep], scores[keep, None]), dim=1).numpy().astype(np.float64)
