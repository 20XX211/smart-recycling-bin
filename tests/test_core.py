import json
import tempfile
import unittest
from pathlib import Path

from recycling.core import Decision, Prediction, classify_item, load_config


class SortingTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(Path(__file__).resolve().parents[1] / "config.json")

    def test_every_recyclable_label_needs_three_matches(self):
        for label in self.config["lids"]:
            with self.subTest(label=label):
                decision = Decision(self.config)
                result = Prediction(label, 0.95, 0.80)
                self.assertIsNone(decision.observe(result))
                self.assertIsNone(decision.observe(result))
                self.assertEqual(label, decision.observe(result))

    def test_ineligible_frame_breaks_streak(self):
        for label, confidence, margin in (
            ("glass", 0.60, 0.25),
            ("glass", 0.88, 0.05),
            ("biodegradable", 0.95, 0.8),
            ("glass", float("nan"), 0.8),
        ):
            with self.subTest(label=label, confidence=confidence, margin=margin):
                decision = Decision(self.config)
                glass = Prediction("glass", 0.95, 0.8)
                decision.observe(glass)
                decision.observe(glass)
                self.assertIsNone(decision.observe(Prediction(label, confidence, margin)))
                self.assertIsNone(decision.observe(glass))

    def test_change_of_label_breaks_streak(self):
        decision = Decision(self.config)
        metal = Prediction("metal", 0.95, 0.8)
        decision.observe(metal)
        decision.observe(metal)
        self.assertIsNone(decision.observe(Prediction("plastic", 0.95, 0.8)))
        self.assertIsNone(decision.observe(metal))

    def test_item_removed_while_last_frame_is_processed(self):
        occupied = iter([True, True, True, True, True, False])
        answer = classify_item(
            self.config, lambda: next(occupied), lambda: Prediction("metal", 0.95, 0.8)
        )
        self.assertIsNone(answer)

    def test_shared_gpio_is_rejected(self):
        self.config["presence_pin"] = self.config["lids"]["metal"]["pin"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(self.config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unique"):
                load_config(path)


if __name__ == "__main__":
    unittest.main()
