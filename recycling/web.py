"""Browser demo with simulated lid events and optional photo inference."""
import argparse
import base64
import io
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .core import Prediction, load_config, rejection_reason
from .hardware import camera
from .monitor import TrayMonitor
from .vision import Classifier

PAGE = Path(__file__).with_name("dashboard.html")
SAMPLES = {
    "plastic": Prediction("plastic", 0.98, 0.94),
    "metal": Prediction("metal", 0.97, 0.91),
    "glass": Prediction("glass", 0.96, 0.90),
    "other": Prediction("biodegradable", 0.99, 0.98),
    "uncertain": Prediction("glass", 0.51, 0.05),
}
MAX_IMAGE_BYTES = 8 * 1024 * 1024


def handler(config, model_path):
    classifier = None
    model_lock = threading.Lock()
    camera_lock = threading.Lock()

    def predict(frame):
        nonlocal classifier
        with model_lock:
            if classifier is None:
                classifier = Classifier(model_path, config)
            return classifier.predict(frame)

    def result(prediction):
        reason = rejection_reason(config, prediction)
        return dict(
            label=prediction.label, item=prediction.item, confidence=prediction.confidence,
            margin=prediction.margin, lid=prediction.label if reason is None else None,
            rejection=reason, open_seconds=config["open_seconds"],
        )

    class Dashboard(BaseHTTPRequestHandler):
        def send_content(self, status, content_type, data):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def send_json(self, status, **data):
            self.send_content(status, "application/json", json.dumps(data).encode())

        def do_GET(self):
            if self.path == "/":
                self.send_content(200, "text/html; charset=utf-8", PAGE.read_bytes())
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path == "/monitor":
                self.monitor()
                return
            if self.path.startswith("/demo/"):
                sample = SAMPLES.get(self.path.removeprefix("/demo/"))
                if sample is None:
                    self.send_json(404, error="Unknown sample.")
                    return
                self.send_json(200, **result(sample))
                return
            if self.path != "/predict":
                self.send_json(404, error="Page not found.")
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                size = 0
            if not 0 < size <= MAX_IMAGE_BYTES:
                self.send_json(400, error="Choose a photo no larger than 8 MB.")
                return

            try:
                import numpy as np
                from PIL import Image, ImageOps

                self.connection.settimeout(10)
                with Image.open(io.BytesIO(self.rfile.read(size))) as source:
                    if source.width * source.height > 12_000_000:
                        raise ValueError("Image too large")
                    image = ImageOps.exif_transpose(source).convert("RGB")
                bgr = np.array(image)[:, :, ::-1].copy()
            except ImportError:
                self.send_json(503, error="Install the image classification dependencies first.")
                return
            except (OSError, ValueError, Image.DecompressionBombError):
                self.send_json(400, error="Could not read the photo. Choose a JPG or PNG file.")
                return

            try:
                prediction = predict(bgr)
            except Exception as error:
                self.log_error("Photo inference failed: %s", error)
                self.send_json(503, error="Classification is unavailable. Check the dependencies and model file.")
                return
            self.send_json(200, **result(prediction))

        def monitor(self):
            if self.headers.get("X-Bin-Monitor") != "1":
                self.send_json(403, error="Start detection from the dashboard.")
                return
            if not camera_lock.acquire(blocking=False):
                self.send_json(409, error="Camera busy. Try again in a moment.")
                return
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.end_headers()
                self.connection.settimeout(8)
                self.stream_camera()
            except (BrokenPipeError, ConnectionError, TimeoutError):
                return
            except Exception as error:
                self.log_error("Camera stream failed: %s", error)
                self.write_event(error="Camera unavailable. Check the camera and run the web app on the Pi.")
            finally:
                camera_lock.release()

        def write_event(self, **data):
            self.wfile.write((json.dumps(data) + "\n").encode())

        def stream_camera(self):
            import cv2

            tray = TrayMonitor(config)
            with camera(config) as read:
                while True:
                    frame = read()
                    try:
                        state, prediction = tray.update(frame, predict)
                    except Exception as error:
                        self.log_error("Recognition failed: %s", error)
                        self.write_event(error="Classification is unavailable. Check the dependencies and model file.")
                        return
                    height, width = frame.shape[:2]
                    if width > 480:
                        frame = cv2.resize(frame, (480, round(height * 480 / width)))
                    ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
                    if not ok:
                        raise RuntimeError("Cannot encode camera preview")
                    self.write_event(
                        state=state, preview=base64.b64encode(jpeg).decode("ascii"),
                        result=result(prediction) if prediction else None,
                    )
                    time.sleep(0.09)

    return Dashboard


def main():
    parser = argparse.ArgumentParser(description="Smart recycling bin browser demo")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--model", default="models/waste_classifier.onnx")
    args = parser.parse_args()
    config = load_config(args.config)
    with ThreadingHTTPServer((args.host, args.port), handler(config, args.model)) as server:
        print(f"Open http://{args.host}:{args.port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
