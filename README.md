# Pandemic Vision

Finds people without masks and people standing too close to each other in a video stream, and shows the statistics on a dashboard.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/dashboard-dark.jpg">
  <img alt="Dashboard with the number of visitors, the share of people in masks, the latest violations and hourly charts" src="docs/dashboard-light.jpg">
</picture>

<sub>The screenshot is made in the demo mode: the frames come from a real shop camera, the numbers are simulated.</sub>

## Features

- Counts visitors, people with and without masks, and social distance violations. Each person is counted once.
- Marks violations on the video and saves the latest frame of each kind.
- Writes the statistics to CSV files.
- Builds a dashboard for the last 24 hours or 7 days. It is a local page that needs no server or internet connection and updates itself while the program is running.

## Try the demo

You need Python 3.10 or newer. The demo works without a camera and model weights.

```bash
git clone https://github.com/xmarva/pandemic-vision.git
cd pandemic-vision
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pandemic_vision --demo
```

The program prints the address of the dashboard, open it in a browser.

## Analyse your own video

1. Put the model weights into the `weights` folder:

   | File | Modes | Where to get it |
   | --- | --- | --- |
   | `yolov3.weights` | `dist`, `all` | [official YOLOv3 weights](https://pjreddie.com/media/files/yolov3.weights), 248 MB |
   | `resnet50.pth` | `masks`, `all` | the ResNet-50 model of [Pytorch_Retinaface](https://github.com/biubug6/Pytorch_Retinaface), renamed |
   | `mask_classifier.pt` | `masks`, `all` | [project folder](https://drive.google.com/drive/folders/1EKFkLothr-JZqdVtKciUt6H9kbxs7BXu?usp=sharing), empty at the moment |

   Until the mask classifier is uploaded again, you can use the `dist` mode or your own classifier: a torchvision ResNet-34 with two outputs, `no_mask` and `with_mask`.
2. [Calibrate the distance](#distance-calibration) for your camera.
3. Start the program with a video file, a stream address or a camera number:

```bash
python -m pandemic_vision videos/shop.mp4 --mode dist
```

Press <kbd>Esc</kbd> or <kbd>Q</kbd> in the video window to stop.

| Option | Meaning | Default |
| --- | --- | --- |
| `-m`, `--mode` | `masks`, `dist` (social distance) or `all` | `all` |
| `-s`, `--statistics` | `enabled` or `disabled` | `enabled` |
| `-o`, `--output` | folder for the statistics and the dashboard | `statistics` |
| `--interval` | seconds between saves | `10` |
| `--device` | `cuda`, `mps` or `cpu` | the best available |
| `--no-window` | do not show the video | |

Detection thresholds and other settings are in [`pandemic_vision/config.py`](pandemic_vision/config.py).

### Results

```
statistics/
├── index.html              the dashboard
├── data/
│   ├── masks.csv           time, with_mask, no_mask
│   └── distance.csv        time, people, violations
└── screenshots/
    ├── no_mask.jpg         the last frame with a person without a mask
    └── distance.jpg        the last frame with a distance violation
```

New runs add to the existing statistics. The screenshots show real people, so think about who can open this folder.

### Distance calibration

The program measures distances on the floor, not in the picture. [`configs/homography.txt`](configs/homography.txt) links the two: it lists points of the image in pixels and the same points on the floor plan, at least four, in the same order. Floor tiles are a handy ruler.

The file in the repository fits only the camera it was made for. Replace the points with your own and set `min_distance` in `config.py` in the units of your floor plan. If the plan is in centimeters, `150` means 1.5 meters.

## Docker

```bash
docker build -t pandemic-vision .
docker run --rm \
  -v "$PWD/weights:/app/weights:ro" \
  -v "$PWD/videos:/app/videos:ro" \
  -v "$PWD/statistics:/app/statistics" \
  pandemic-vision videos/shop.mp4 --mode dist
```

The image runs on the CPU. For an NVIDIA GPU, build it with a CUDA version of PyTorch, for example `--build-arg TORCH=cu126`, and add `--gpus all` to `docker run`.

## How it works

1. YOLOv3 finds people, and the SORT tracker gives each of them an ID.
2. The point between a person's feet is projected onto the floor plan. Two people closer than `min_distance` are a violation, and each pair is counted once.
3. RetinaFace looks for a face inside each person's box, and a ResNet-34 classifier decides whether it wears a mask.

In the `masks` mode there is no person detection, so faces are tracked instead of people.

## Development

```bash
pip install -r requirements-dev.txt
pytest
ruff check .
```

The tests cover everything except the neural networks.

## Credits

- [SORT](https://github.com/abewley/sort) by Alex Bewley
- [Pytorch_Retinaface](https://github.com/biubug6/Pytorch_Retinaface)
- [YOLOv3](https://pjreddie.com/darknet/yolo/) by Joseph Redmon and Ali Farhadi

## License

[Apache License 2.0](LICENSE), except [`pandemic_vision/sort.py`](pandemic_vision/sort.py), which is based on SORT and distributed under GPL-3.0.
