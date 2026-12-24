"""YOLOv3 (Darknet) network, inference only."""

from pathlib import Path

import numpy as np
import torch
from torch import nn


def parse_config(path):
    """Read a Darknet .cfg file into a list of {option: value} blocks."""
    blocks = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("["):
            blocks.append({"type": line[1:-1].strip()})
        else:
            key, value = line.split("=", 1)
            blocks[-1][key.strip()] = value.strip()
    return blocks


def _int_list(value):
    return [int(item) for item in value.split(",")]


class YOLOLayer(nn.Module):
    """Turns a feature map into boxes in network input pixels."""

    def __init__(self, anchors, num_classes):
        super().__init__()
        self.num_classes = num_classes
        self.register_buffer("anchors", torch.tensor(anchors, dtype=torch.float32), persistent=False)

    def forward(self, x, image_size):
        batch, _, grid, _ = x.shape
        stride = image_size / grid
        x = x.view(batch, len(self.anchors), 5 + self.num_classes, grid, grid)
        x = x.permute(0, 1, 3, 4, 2)

        steps = torch.arange(grid, dtype=x.dtype, device=x.device)
        grid_y, grid_x = torch.meshgrid(steps, steps, indexing="ij")
        center = (torch.sigmoid(x[..., :2]) + torch.stack((grid_x, grid_y), dim=-1)) * stride
        size = torch.exp(x[..., 2:4]) * self.anchors.view(1, -1, 1, 1, 2)
        scores = torch.sigmoid(x[..., 4:])
        return torch.cat((center, size, scores), dim=-1).reshape(batch, -1, 5 + self.num_classes)


class Darknet(nn.Module):
    """Network described by a Darknet config file."""

    def __init__(self, config_path):
        super().__init__()
        settings, *self.blocks = parse_config(config_path)
        self.layers = nn.ModuleList()
        channels = [int(settings["channels"])]

        for block in self.blocks:
            kind = block["type"]
            layer, out_channels = nn.Identity(), channels[-1]
            if kind == "convolutional":
                out_channels = int(block["filters"])
                layer = self._convolution(block, channels[-1], out_channels)
            elif kind == "upsample":
                layer = nn.Upsample(scale_factor=int(block["stride"]), mode="nearest")
            elif kind == "route":
                # channels[0] is the input image, so absolute indices are shifted by one
                sources = _int_list(block["layers"])
                out_channels = sum(channels[1:][source] for source in sources)
            elif kind == "yolo":
                pairs = np.reshape(_int_list(block["anchors"]), (-1, 2))
                layer = YOLOLayer(pairs[_int_list(block["mask"])], int(block["classes"]))
            elif kind != "shortcut":
                raise ValueError(f"Unsupported Darknet layer: {kind}")
            self.layers.append(layer)
            channels.append(out_channels)

    @staticmethod
    def _convolution(block, in_channels, out_channels):
        size = int(block["size"])
        normalize = bool(int(block.get("batch_normalize", 0)))
        layers = [
            nn.Conv2d(
                in_channels,
                out_channels,
                size,
                stride=int(block["stride"]),
                padding=(size - 1) // 2 if int(block["pad"]) else 0,
                bias=not normalize,
            )
        ]
        if normalize:
            layers.append(nn.BatchNorm2d(out_channels))
        if block["activation"] == "leaky":
            layers.append(nn.LeakyReLU(0.1))
        return nn.Sequential(*layers)

    def forward(self, x):
        """Return (batch, boxes, 5 + classes): cx, cy, w, h, objectness, class scores."""
        image_size = x.shape[-1]
        outputs, detections = [], []
        for block, layer in zip(self.blocks, self.layers):
            kind = block["type"]
            if kind == "route":
                x = torch.cat([outputs[source] for source in _int_list(block["layers"])], dim=1)
            elif kind == "shortcut":
                x = outputs[-1] + outputs[int(block["from"])]
            elif kind == "yolo":
                detections.append(layer(x, image_size))
            else:
                x = layer(x)
            outputs.append(x)
        return torch.cat(detections, dim=1)

    def load_darknet_weights(self, path):
        """Load a binary .weights file."""
        with open(path, "rb") as file:
            np.fromfile(file, dtype=np.int32, count=5)  # header
            weights = torch.from_numpy(np.fromfile(file, dtype=np.float32))

        position = 0
        for block, layer in zip(self.blocks, self.layers):
            if block["type"] != "convolutional":
                continue
            convolution = layer[0]
            if isinstance(layer[1] if len(layer) > 1 else None, nn.BatchNorm2d):
                norm = layer[1]
                targets = [norm.bias, norm.weight, norm.running_mean, norm.running_var]
            else:
                targets = [convolution.bias]
            for target in [*targets, convolution.weight]:
                chunk = weights[position : position + target.numel()]
                if chunk.numel() != target.numel():
                    raise ValueError(f"{path} is too short for this network, is the download complete?")
                target.data.copy_(chunk.view_as(target))
                position += target.numel()
