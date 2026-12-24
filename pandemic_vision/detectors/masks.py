import cv2
import torch
from PIL import Image
from torch import nn
from torchvision import transforms
from torchvision.models import resnet34

WITH_MASK = 1  # the classifier was trained on ["no_mask", "with_mask"]


class MaskClassifier:
    """ResNet-34 that tells whether a cropped face wears a mask."""

    def __init__(self, config, device):
        self.device = device
        self.model = resnet34(weights=None)
        self.model.fc = nn.Linear(self.model.fc.in_features, 2)
        self.model.load_state_dict(torch.load(config.mask_weights, map_location="cpu", weights_only=True))
        self.model.to(device).eval()
        self.transform = transforms.Compose(
            [
                transforms.Resize(128),
                transforms.CenterCrop(128),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    @torch.inference_mode()
    def __call__(self, face):
        """Return True if the person in a BGR face crop wears a mask."""
        image = Image.fromarray(cv2.cvtColor(face, cv2.COLOR_BGR2RGB))
        scores = self.model(self.transform(image).unsqueeze(0).to(self.device))[0]
        return int(scores.argmax()) == WITH_MASK
