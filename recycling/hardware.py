import logging
import time
from contextlib import contextmanager


@contextmanager
def camera(config):
    if config["camera"] == "pi":
        from picamera2 import Picamera2

        device = Picamera2()
        try:
            # Picamera2 RGB888 is laid out as BGR bytes for OpenCV.
            mode = device.create_video_configuration(
                main={"format": "RGB888", "size": (640, 480)}, queue=False
            )
            device.configure(mode)
            if "AfMode" in device.camera_controls:
                from libcamera import controls

                device.set_controls({"AfMode": controls.AfModeEnum.Continuous})
            device.start()
            yield device.capture_array
        finally:
            device.close()
    else:
        import cv2

        device = cv2.VideoCapture(config["usb_index"])
        try:
            if not device.isOpened():
                raise RuntimeError("Cannot open USB camera")
            device.set(cv2.CAP_PROP_AUTOFOCUS, 1)
            device.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            def read():
                ok, frame = device.read()
                if not ok:
                    raise RuntimeError("USB camera read failed")
                return frame

            yield read
        finally:
            device.release()


class ServoLids:
    def __init__(self, config, stack):
        from gpiozero import Servo

        self.config = config
        self.servos = {}
        for label, lid in config["lids"].items():
            servo = stack.enter_context(Servo(lid["pin"], initial_value=None))
            servo.value = lid["closed"]
            time.sleep(config["close_seconds"])
            self.servos[label] = servo

    def cycle(self, label):
        servo = self.servos[label]
        lid = self.config["lids"][label]
        try:
            logging.info("OPEN %s", label)
            servo.value = lid["open"]
            time.sleep(self.config["open_seconds"])
        finally:
            servo.value = lid["closed"]
            time.sleep(self.config["close_seconds"])
            logging.info("CLOSE %s", label)


class SimulatedLids:
    def cycle(self, label):
        logging.info("SIM OPEN %s", label)
        logging.info("SIM CLOSE %s", label)
