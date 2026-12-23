import unittest
from pathlib import Path
from unittest.mock import Mock

from recycling.core import Prediction, load_config, rejection_reason
from recycling.monitor import TrayMonitor


class MonitorTests(unittest.TestCase):
    def setUp(self):
        try:
            import cv2
            import numpy as np
        except ImportError:
            self.skipTest("Camera tests require OpenCV and NumPy")
        self.config = load_config(Path(__file__).resolve().parents[1] / "config.json")
        self.monitor = TrayMonitor(self.config)
        self.predict = Mock(return_value=Prediction("plastic", 0.95, 0.85))
        self.empty = np.full((120, 160, 3), 140, dtype=np.uint8)
        self.item = self.empty.copy()
        self.item[30:90, 60:100] = 30
        self.update(self.empty, 0)
        self.assertEqual(self.update(self.empty, 1.6), ("ready", None))

    def update(self, frame, now):
        return self.monitor.update(frame, self.predict, now=now)

    def test_one_result_until_tray_clears(self):
        self.update(self.item, 2)
        self.update(self.item, 2.7)
        self.update(self.item, 2.9)
        self.assertEqual(self.update(self.item, 3.1), ("result", self.predict.return_value))
        self.update(self.item, 9)
        self.update(self.empty, 10)
        self.update(self.item, 10.2)
        self.assertEqual(self.update(self.item, 11), ("remove", None))
        self.assertEqual(self.predict.call_count, 3)
        self.update(self.empty, 12)
        self.assertEqual(self.update(self.empty, 12.6), ("ready", None))
        self.update(self.item, 13)
        self.assertEqual(self.update(self.item, 13.7), ("recognizing", None))

    def test_motion_and_brightness_do_not_trigger_recognition(self):
        self.update(self.empty + 35, 2)
        self.update(self.empty + 35, 3)
        self.update(self.item, 4)
        self.update(self.item[:, ::2], 4.5)
        self.update(self.empty, 4.7)
        self.predict.assert_not_called()

    def test_disagreement_blocks_routing(self):
        self.predict.side_effect = [
            Prediction("plastic", 0.96, 0.90),
            Prediction("glass", 0.95, 0.92),
            Prediction("plastic", 0.97, 0.90),
        ]
        for moment in (2, 2.7, 3):
            self.update(self.item, moment)
        self.assertEqual(self.update(self.item, 3.3), ("unstable", None))

    def test_mouse_is_never_routed_to_a_material_lid(self):
        mouse = Prediction("mouse", 0.99, 0.98, "mouse")
        self.assertEqual(rejection_reason(self.config, mouse), "electronics")
