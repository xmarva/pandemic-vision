"""Saves statistics, violation screenshots and the dashboard."""

import csv
import json
import os
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import cv2

WEB = Path(__file__).parent / "web"
TIME_FORMAT = "%Y-%m-%d %H:%M:%S"
HISTORY = timedelta(days=14)  # the dashboard compares the last 7 days with the 7 days before

TABLES = {
    "masks": ("with_mask", "no_mask"),
    "distance": ("people", "violations"),
}
METRICS = tuple(metric for columns in TABLES.values() for metric in columns)


class Recorder:
    """Collects results and writes them to `output` every `interval` seconds.

    output/index.html            the dashboard, open it in a browser
    output/data/masks.csv        time, with_mask, no_mask (modes "masks" and "all")
    output/data/distance.csv     time, people, violations (modes "dist" and "all")
    output/screenshots/*.jpg     the last frame with each kind of violation
    """

    def __init__(self, output, interval=10, source="", mode="all", simulated=False):
        self.output = Path(output)
        self.interval = timedelta(seconds=interval)
        self.info = {"source": source, "mode": mode, "interval": interval, "simulated": simulated}
        self.tables = {"masks": ["masks"], "dist": ["distance"], "all": ["masks", "distance"]}[mode]
        self.screenshots = {}
        self.counts = Counter()
        self.last_save = None

        for folder in ("data", "screenshots"):
            (self.output / folder).mkdir(parents=True, exist_ok=True)
        for asset in WEB.iterdir():
            shutil.copyfile(asset, self.output / asset.name)
        self.hours = self._load_history()

    def add(self, result, annotated_frame, now=None):
        """Register one analysed frame."""
        now = now or datetime.now()
        self.last_save = self.last_save or now
        self.counts.update(
            people=result.new_people,
            with_mask=result.new_with_mask,
            no_mask=result.new_no_mask,
            violations=result.new_violations,
        )
        if any(person.has_mask is False for person in result.people):
            self.screenshots["no_mask"] = annotated_frame, now
        if result.close_pairs:
            self.screenshots["distance"] = annotated_frame, now
        if now - self.last_save >= self.interval:
            self.save(now)

    def save(self, now=None):
        """Write everything collected since the last save."""
        now = now or datetime.now()
        for table in self.tables:
            self._append(table, now, [self.counts[column] for column in TABLES[table]])
        self.hours[now.replace(minute=0, second=0, microsecond=0)].update(self.counts)

        for name, (frame, time) in self.screenshots.items():
            path = self.output / "screenshots" / f"{name}.jpg"
            cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            os.utime(path, (time.timestamp(), time.timestamp()))

        self.counts = Counter()
        self.screenshots = {}
        self.last_save = now
        self._write_dashboard(now)

    def _path(self, table):
        return self.output / "data" / f"{table}.csv"

    def _append(self, table, now, values):
        path = self._path(table)
        is_new = not path.exists()
        with path.open("a", newline="") as file:
            writer = csv.writer(file)
            if is_new:
                writer.writerow(["time", *TABLES[table]])
            writer.writerow([now.strftime(TIME_FORMAT), *values])

    def _load_history(self):
        """Hourly totals from earlier runs."""
        hours = defaultdict(Counter)
        for table, columns in TABLES.items():
            if not self._path(table).exists():
                continue
            with self._path(table).open(newline="") as file:
                for row in csv.DictReader(file):
                    hour = datetime.strptime(row["time"], TIME_FORMAT).replace(minute=0, second=0)
                    hours[hour].update({column: int(row[column]) for column in columns})
        return hours

    def _write_dashboard(self, now):
        screenshots = {}
        for path in (self.output / "screenshots").glob("*.jpg"):
            taken = datetime.fromtimestamp(path.stat().st_mtime)
            screenshots[path.stem] = {"file": f"screenshots/{path.name}", "time": taken.isoformat(timespec="seconds")}
        data = {
            **self.info,
            "updated": now.isoformat(timespec="seconds"),
            "screenshots": screenshots,
            "hours": [
                {"time": hour.isoformat(timespec="minutes"), **{metric: self.hours[hour][metric] for metric in METRICS}}
                for hour in sorted(self.hours)
                if hour > now - HISTORY
            ],
        }
        # A script instead of plain JSON, browsers do not let local pages fetch files.
        # The rename is atomic, so an open dashboard never reads half of the file.
        draft = self.output / "data.js.tmp"
        draft.write_text(f"window.pandemicVision?.({json.dumps(data)});\n")
        draft.replace(self.output / "data.js")
