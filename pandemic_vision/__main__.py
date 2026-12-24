"""Command line entry point: python -m pandemic_vision"""

import argparse
import sys
from pathlib import Path

import cv2

from .analyzer import MODES, Analyzer
from .config import ROOT, Config
from .overlay import draw, draw_totals
from .recorder import Recorder

WINDOW = "Pandemic Vision"
QUIT_KEYS = {27, ord("q")}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m pandemic_vision",
        description="Find people without masks and people standing too close to each other in a video.",
    )
    parser.add_argument("source", nargs="?", help="video file, stream URL or camera number")
    parser.add_argument("-m", "--mode", choices=MODES, default="all", help="what to look for (default: %(default)s)")
    parser.add_argument(
        "-s",
        "--statistics",
        choices=("enabled", "disabled"),
        default="enabled",
        help="save statistics and update the dashboard (default: %(default)s)",
    )
    parser.add_argument("-o", "--output", type=Path, help="where to save statistics (default: statistics)")
    parser.add_argument("--interval", type=float, default=10, help="seconds between saves (default: %(default)s)")
    parser.add_argument("--device", help="cuda, mps or cpu (default: the best available)")
    parser.add_argument("--no-window", action="store_true", help="do not show the video, for servers and Docker")
    parser.add_argument("--demo", action="store_true", help="build a dashboard from simulated data, needs no weights")
    args = parser.parse_args(argv)
    if not args.demo and args.source is None:
        parser.error("a video source is required, or use --demo")
    return args


def build_analyzer(mode, config, device=None):
    """Load the models a mode needs."""
    needed = {
        "masks": [config.face_weights, config.mask_weights],
        "dist": [config.yolo_weights],
        "all": [config.yolo_weights, config.face_weights, config.mask_weights],
    }[mode]
    missing = [str(path) for path in needed if not path.exists()]
    if missing:
        sys.exit("Model weights not found, see README.md for the download link:\n  " + "\n  ".join(missing))

    import torch  # slow to import, and the demo does not need it

    from .detectors import FaceDetector, MaskClassifier, PersonDetector

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Loading models on {device}")
    detectors = {}
    if mode != "masks":
        detectors["detect_people"] = PersonDetector(config, device)
    if mode != "dist":
        detectors["detect_faces"] = FaceDetector(config, device)
        detectors["wears_mask"] = MaskClassifier(config, device)
    return Analyzer(mode, config, **detectors)


def open_video(source):
    video = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not video.isOpened():
        sys.exit(f"Cannot open video source: {source}")
    video.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return video


def run(video, analyzer, recorder=None, window=True, stride=1):
    """Analyse a video until it ends or the user quits."""
    people = violations = index = 0
    try:
        while video.grab():
            index += 1
            if (index - 1) % stride:
                continue
            ok, frame = video.retrieve()
            if not ok:
                break
            result = analyzer(frame)
            annotated = draw(frame, result)
            people += result.new_people
            violations += result.new_violations + result.new_no_mask
            if recorder:
                recorder.add(result, annotated)
            if window:
                cv2.imshow(WINDOW, draw_totals(annotated.copy(), people, violations))
                if cv2.waitKey(1) & 0xFF in QUIT_KEYS:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        if recorder:
            recorder.save()
        video.release()
        if window:
            cv2.destroyAllWindows()
    print(f"People: {people}, violations: {violations}")


def main(argv=None):
    args = parse_args(argv)
    if args.demo:
        from .demo import build_demo

        output = args.output or ROOT / "statistics-demo"
        build_demo(output)
    else:
        config = Config()
        output = args.output or ROOT / "statistics"
        analyzer = build_analyzer(args.mode, config, args.device)
        video = open_video(args.source)
        recorder = None
        if args.statistics == "enabled":
            # Stream URLs often contain a password, keep it out of the dashboard
            name = Path(args.source).name if Path(args.source).exists() else "Live camera"
            recorder = Recorder(output, args.interval, source=name, mode=args.mode)
        run(video, analyzer, recorder, window=not args.no_window, stride=config.frame_stride)
    if args.demo or args.statistics == "enabled":
        print(f"Dashboard: {(output / 'index.html').resolve().as_uri()}")


if __name__ == "__main__":
    main()
