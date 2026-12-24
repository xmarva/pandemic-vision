"""RetinaFace with a ResNet-50 backbone, inference only.

Based on https://github.com/biubug6/Pytorch_Retinaface. Attribute names match the
published checkpoint. The facial landmark head is left out because nothing uses it.
"""

from math import ceil

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50
from torchvision.models._utils import IntermediateLayerGetter

MIN_SIZES = ((16, 32), (64, 128), (256, 512))
STEPS = (8, 16, 32)
VARIANCE = (0.1, 0.2)
CHANNELS = 256


def _conv(in_channels, out_channels, kernel, relu=True):
    layers = [
        nn.Conv2d(in_channels, out_channels, kernel, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(out_channels),
    ]
    if relu:
        layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class SSH(nn.Module):
    """Context module that mixes 3x3, 5x5 and 7x7 receptive fields."""

    def __init__(self, channels):
        super().__init__()
        self.conv3X3 = _conv(channels, channels // 2, 3, relu=False)
        self.conv5X5_1 = _conv(channels, channels // 4, 3)
        self.conv5X5_2 = _conv(channels // 4, channels // 4, 3, relu=False)
        self.conv7X7_2 = _conv(channels // 4, channels // 4, 3)
        self.conv7x7_3 = _conv(channels // 4, channels // 4, 3, relu=False)

    def forward(self, x):
        shared = self.conv5X5_1(x)
        branches = self.conv3X3(x), self.conv5X5_2(shared), self.conv7x7_3(self.conv7X7_2(shared))
        return F.relu(torch.cat(branches, dim=1))


class FPN(nn.Module):
    """Feature pyramid over three backbone stages."""

    def __init__(self, in_channels, channels):
        super().__init__()
        self.output1 = _conv(in_channels[0], channels, 1)
        self.output2 = _conv(in_channels[1], channels, 1)
        self.output3 = _conv(in_channels[2], channels, 1)
        self.merge1 = _conv(channels, channels, 3)
        self.merge2 = _conv(channels, channels, 3)

    def forward(self, stages):
        low, middle, high = stages
        low, middle, high = self.output1(low), self.output2(middle), self.output3(high)
        middle = self.merge2(middle + F.interpolate(high, size=middle.shape[2:], mode="nearest"))
        low = self.merge1(low + F.interpolate(middle, size=low.shape[2:], mode="nearest"))
        return low, middle, high


class Head(nn.Module):
    """1x1 convolution that predicts `values` numbers per anchor."""

    def __init__(self, channels, values, anchors=2):
        super().__init__()
        self.values = values
        self.conv1x1 = nn.Conv2d(channels, anchors * values, 1)

    def forward(self, x):
        return self.conv1x1(x).permute(0, 2, 3, 1).reshape(x.shape[0], -1, self.values)


class RetinaFace(nn.Module):
    def __init__(self):
        super().__init__()
        stages = {"layer2": 1, "layer3": 2, "layer4": 3}
        self.body = IntermediateLayerGetter(resnet50(weights=None), stages)
        self.fpn = FPN((512, 1024, 2048), CHANNELS)
        self.ssh1, self.ssh2, self.ssh3 = SSH(CHANNELS), SSH(CHANNELS), SSH(CHANNELS)
        self.ClassHead = nn.ModuleList(Head(CHANNELS, 2) for _ in STEPS)
        self.BboxHead = nn.ModuleList(Head(CHANNELS, 4) for _ in STEPS)

    def forward(self, x):
        """Return box offsets (batch, anchors, 4) and face probabilities (batch, anchors)."""
        pyramid = self.fpn(self.body(x).values())
        features = [ssh(level) for ssh, level in zip((self.ssh1, self.ssh2, self.ssh3), pyramid)]
        boxes = torch.cat([head(feature) for head, feature in zip(self.BboxHead, features)], dim=1)
        classes = torch.cat([head(feature) for head, feature in zip(self.ClassHead, features)], dim=1)
        return boxes, classes.softmax(dim=-1)[..., 1]

    def load_checkpoint(self, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        state = {key.removeprefix("module."): value for key, value in state.get("state_dict", state).items()}
        missing = self.load_state_dict(state, strict=False).missing_keys
        if missing:
            raise ValueError(f"{path} is not a RetinaFace ResNet-50 checkpoint, missing: {missing[:3]}")


def prior_boxes(height, width):
    """Anchor boxes (cx, cy, w, h) relative to the image size."""
    levels = []
    for step, sizes in zip(STEPS, MIN_SIZES):
        rows = (torch.arange(ceil(height / step)) + 0.5) * step / height
        columns = (torch.arange(ceil(width / step)) + 0.5) * step / width
        cy, cx = torch.meshgrid(rows, columns, indexing="ij")
        centers = torch.stack((cx, cy), dim=-1).view(-1, 1, 2).expand(-1, len(sizes), 2)
        shapes = torch.tensor([[size / width, size / height] for size in sizes]).expand_as(centers)
        levels.append(torch.cat((centers, shapes), dim=-1).view(-1, 4))
    return torch.cat(levels)


def decode_boxes(offsets, priors):
    """Apply predicted offsets to priors, return relative x1, y1, x2, y2."""
    center = priors[:, :2] + offsets[:, :2] * VARIANCE[0] * priors[:, 2:]
    size = priors[:, 2:] * torch.exp(offsets[:, 2:] * VARIANCE[1])
    return torch.cat((center - size / 2, center + size / 2), dim=1)
