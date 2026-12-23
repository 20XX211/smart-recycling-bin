import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

LABELS = ("metal", "plastic", "glass", "biodegradable")
ROUTABLE = frozenset(LABELS[:3])


def load_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if config["camera"] not in {"pi", "usb"}:
        raise ValueError("camera must be pi or usb")
    if type(config["usb_index"]) is not int or config["usb_index"] < 0:
        raise ValueError("usb_index must be a nonnegative integer")
    if set(config["lids"]) != ROUTABLE:
        raise ValueError("Configure one lid per recyclable class")
    pins = [config["presence_pin"]]
    for lid in config["lids"].values():
        pins.append(lid["pin"])
        if not all(-1 <= lid[name] <= 1 for name in ("open", "closed")):
            raise ValueError("Servo positions must be between -1 and 1")
        if lid["closed"] == lid["open"]:
            raise ValueError("Open and closed positions must differ")
    if any(type(pin) is not int or not 2 <= pin <= 27 for pin in pins):
        raise ValueError("Use BCM pin numbers 2 through 27")
    if len(set(pins)) != len(pins):
        raise ValueError("Each GPIO assignment must be unique")
    for key in ("min_confidence", "min_margin"):
        if not 0 < config[key] <= 1:
            raise ValueError(f"{key} must be in (0, 1]")
    if type(config["stable_frames"]) is not int or config["stable_frames"] < 1:
        raise ValueError("stable_frames must be a positive integer")
    for key in ("clear_seconds", "observe_seconds", "open_seconds", "close_seconds"):
        if not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    return config


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float
    margin: float
    item: str | None = None


def rejection_reason(config, prediction):
    """Check one prediction before applying any live camera stability rules."""
    if prediction.label == "mouse":
        return "electronics"
    if prediction.label not in ROUTABLE:
        return "unsupported"
    if not config["min_confidence"] <= prediction.confidence <= 1:
        return "low_confidence"
    if not config["min_margin"] <= prediction.margin <= 1:
        return "small_margin"
    return None


class Decision:
    def __init__(self, config):
        self.config = config
        self.previous = None
        self.streak = 0

    def observe(self, result):
        if rejection_reason(self.config, result):
            self.previous = None
            self.streak = 0
            return None
        self.streak = self.streak + 1 if result.label == self.previous else 1
        self.previous = result.label
        if self.streak >= self.config["stable_frames"]:
            return result.label
        return None


def await_clear(occupied, duration):
    clear_since = time.monotonic()
    while True:
        if occupied():
            clear_since = time.monotonic()
        elif time.monotonic() - clear_since >= duration:
            return
        time.sleep(0.03)


def classify_item(config, occupied, predict):
    decision = Decision(config)
    deadline = time.monotonic() + config["observe_seconds"]
    while occupied() and time.monotonic() < deadline:
        result = predict()
        if not occupied() or time.monotonic() >= deadline:
            break
        label = decision.observe(result)
        if label is not None:
            return label
    return None
