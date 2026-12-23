from pathlib import Path

from .core import LABELS, Prediction, rejection_reason


class Classifier:
    def __init__(self, model, config=None):
        import cv2
        import numpy as np
        import onnxruntime as ort

        if not Path(model).is_file():
            raise FileNotFoundError(f"Missing {model}. Run the model download command in README.md.")
        self.cv2 = cv2
        self.np = np
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(model), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.config = config
        self.segmenter = None
        foreground_model = Path(model).with_name("u2netp.onnx")
        if config is not None and foreground_model.is_file():
            self.segmenter = ort.InferenceSession(
                str(foreground_model), sess_options=options, providers=["CPUExecutionProvider"]
            )
        # Verify that inference and label dimensions work before GPIO initialization.
        self._classify(np.zeros((224, 224, 3), dtype=np.uint8))

    def predict(self, bgr):
        original = self._classify(bgr)
        if self.segmenter is None or original.confidence >= self.config["min_confidence"]:
            return original

        # Retry an uncertain frame only when two views of the subject agree.
        subject = self._foreground(bgr)
        if subject is None:
            return original
        crop, mask = subject
        detail = self._classify(crop)
        if rejection_reason(self.config, detail):
            return original
        # Composite at model resolution to limit memory on the Pi.
        pixels = self.cv2.resize(crop, (224, 224))
        alpha = self.cv2.resize(mask, (224, 224))[:, :, None]
        neutral = (pixels * alpha + 245 * (1 - alpha)).astype(self.np.uint8)
        isolated = self._classify(self.cv2.flip(neutral, 1))
        if isolated.label != detail.label or rejection_reason(self.config, isolated):
            return original
        return min(detail, isolated, key=lambda result: result.confidence)

    def _foreground(self, bgr):
        cv2, np = self.cv2, self.np
        small = cv2.resize(bgr, (320, 320), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32)
        normalized = (rgb / max(float(rgb.max()), 1.0) - self.mean) / self.std
        tensor = np.ascontiguousarray(normalized.transpose(2, 0, 1)[None])
        input_name = self.segmenter.get_inputs()[0].name
        output_name = self.segmenter.get_outputs()[0].name
        mask = self.segmenter.run([output_name], {input_name: tensor})[0][0, 0]
        height, width = bgr.shape[:2]
        mask = cv2.resize(mask, (width, height))
        x, y, w, h = cv2.boundingRect((mask > 0.5).astype(np.uint8))
        # Avoid magnifying tiny details or a subject cut off by the frame.
        if w * h < 0.1 * width * height or x == 0 or y == 0 or x + w >= width or y + h >= height:
            return None
        return bgr[y:y+h, x:x+w], mask[y:y+h, x:x+w]

    def _classify(self, bgr):
        np = self.np
        rgb = self.cv2.cvtColor(bgr, self.cv2.COLOR_BGR2RGB)
        rgb = self.cv2.resize(rgb, (224, 224)).astype(np.float32) / 255
        normalized = (rgb - self.mean) / self.std
        tensor = np.ascontiguousarray(normalized.transpose(2, 0, 1)[None])
        output, = self.session.run([self.output_name], {self.input_name: tensor})
        if output.shape != (1, len(LABELS)) or not np.isfinite(output).all():
            raise RuntimeError("Invalid model output")
        scores = output[0]
        weights = np.exp(scores - scores.max())
        probabilities = weights / weights.sum()
        second, first = np.argsort(probabilities)[-2:]
        return Prediction(
            LABELS[first],
            float(probabilities[first]),
            float(probabilities[first] - probabilities[second]),
        )
