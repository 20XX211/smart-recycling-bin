import argparse
import logging
import signal
import time
from contextlib import ExitStack
from pathlib import Path

from .core import Decision, Prediction, await_clear, classify_item, load_config, rejection_reason
from .hardware import ServoLids, SimulatedLids, camera
from .monitor import TrayMonitor
from .vision import Classifier


def run_demo(config):
    lids = SimulatedLids()
    for label, confidence, margin in (
        ("plastic", 0.98, 0.94),
        ("metal", 0.97, 0.91),
        ("glass", 0.96, 0.90),
        ("biodegradable", 0.99, 0.98),
        ("glass", 0.51, 0.05),
    ):
        decision = Decision(config)
        for _ in range(config["stable_frames"]):
            destination = decision.observe(Prediction(label, confidence, margin))
        if destination is None:
            logging.info("SIM REJECT %s %.0f%%", label, confidence * 100)
        else:
            lids.cycle(destination)


def watch_tray(config, classifier, read_frame, lids):
    tray = TrayMonitor(config)
    last_state = None
    while True:
        state, result = tray.update(read_frame(), classifier.predict)
        if state != last_state:
            logging.info("Tray: %s", state)
            last_state = state
        if result:
            logging.info("Detected %s (%.1f%%)", result.item or result.label, 100 * result.confidence)
            if not rejection_reason(config, result):
                lids.cycle(result.label)


def run_live(config, classifier, actuate, camera_trigger=False):
    with ExitStack() as stack:
        read_frame = stack.enter_context(camera(config))
        read_frame()
        if camera_trigger:
            lids = ServoLids(config, stack) if actuate else SimulatedLids()
            watch_tray(config, classifier, read_frame, lids)
            return

        from gpiozero import DigitalInputDevice

        sensor = stack.enter_context(
            DigitalInputDevice(config["presence_pin"], pull_up=True, bounce_time=0.05)
        )
        lids = ServoLids(config, stack) if actuate else SimulatedLids()

        def occupied():
            return sensor.is_active

        while True:
            logging.info("Waiting for a clear tray")
            await_clear(occupied, config["clear_seconds"])
            logging.info("Ready. Put one item on the tray.")
            while not occupied():
                # Keep a USB camera's frame queue drained while waiting.
                if config["camera"] == "usb":
                    read_frame()
                time.sleep(0.02)
            # Give the user time to move their hand out of the fixed camera view.
            time.sleep(0.25)
            destination = classify_item(
                config, occupied, lambda: classifier.predict(read_frame())
            )
            if destination:
                lids.cycle(destination)
            else:
                logging.info("REJECT: ambiguous, unsupported or removed item")


def stop(_signum, _frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description="Smart recycling bin")
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--model", type=Path, default=Path("models/waste_classifier.onnx"))
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("demo")
    predict = modes.add_parser("predict")
    predict.add_argument("image", type=Path)
    live = modes.add_parser("live")
    live.add_argument("--camera-trigger", action="store_true", help="Detect items against an empty tray using the camera")
    live.add_argument("--actuate", action="store_true", help="Enable physical GPIO lid motion")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    signal.signal(signal.SIGTERM, stop)
    try:
        config = load_config(args.config)
        if args.mode == "demo":
            run_demo(config)
            return 0
        classifier = Classifier(args.model, config)
        if args.mode == "predict":
            from PIL import Image, ImageOps

            with Image.open(args.image) as original:
                image = ImageOps.exif_transpose(original).convert("RGB")
                bgr = classifier.np.array(image)[:, :, ::-1].copy()
            result = classifier.predict(bgr)
            print(f"{result.label} confidence={result.confidence:.3f} margin={result.margin:.3f}")
        else:
            run_live(config, classifier, args.actuate, args.camera_trigger)
    except KeyboardInterrupt:
        logging.info("Stopped")
    except (OSError, ImportError, ValueError, KeyError, TypeError, RuntimeError) as error:
        logging.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
