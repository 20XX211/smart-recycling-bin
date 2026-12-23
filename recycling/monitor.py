"""Detect a new item against an empty, stationary tray."""
import time

from .core import rejection_reason


class TrayMonitor:
    def __init__(self, config):
        self.config = config
        self.background = None
        self.previous = None
        self.settled_since = None
        self.clear_since = None
        self.waiting_for_removal = False
        self.predictions = []

    def update(self, frame, predict, now=None):
        import cv2
        import numpy as np

        now = time.monotonic() if now is None else now
        # Ignore activity near the edges of the live preview.
        small = cv2.resize(frame, (160, 120), interpolation=cv2.INTER_AREA)
        region = cv2.GaussianBlur(small[12:108, 16:144], (5, 5), 0)
        if self.previous is None:
            self.previous = region
            self.settled_since = now
            return "calibrating", None

        motion = cv2.absdiff(region, self.previous).max(axis=2)
        self.previous = region
        if np.mean(motion > 20) > 0.025:
            self.settled_since = now
            self.predictions.clear()
        if self.background is None:
            if now - self.settled_since < 1.5:
                return "calibrating", None
            self.background = region.copy()
            return "ready", None

        # Compensate for global exposure changes before measuring occupancy.
        delta = region.astype(np.int16) - self.background
        delta -= np.median(delta, axis=(0, 1)).astype(np.int16)
        changed = np.mean(np.abs(delta).max(axis=2) > 30)
        if changed < 0.025:
            self.predictions.clear()
            self.settled_since = now
            if self.clear_since is None:
                self.clear_since = now
            if now - self.clear_since >= self.config["clear_seconds"]:
                self.waiting_for_removal = False
            return ("remove" if self.waiting_for_removal else "ready"), None

        self.clear_since = None
        if self.waiting_for_removal:
            return "remove", None
        if changed < 0.065 or now - self.settled_since < 0.6:
            self.predictions.clear()
            return "settling", None

        self.predictions.append(predict(frame))
        if len(self.predictions) < self.config["stable_frames"]:
            return "recognizing", None
        # A cycle reports exactly once, including uncertain or unsupported items.
        readings, self.predictions = self.predictions, []
        self.waiting_for_removal = True
        if len({reading.label for reading in readings}) != 1:
            return "unstable", None
        for reading in readings:
            if rejection_reason(self.config, reading):
                return "result", reading
        return "result", min(readings, key=lambda reading: reading.confidence)
