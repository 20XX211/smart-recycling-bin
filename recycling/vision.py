from pathlib import Path

from .core import LABELS, Prediction


class Classifier:
    def __init__(self, model):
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
        # Verify that inference and label dimensions work before GPIO initialization.
        self.predict(np.zeros((224, 224, 3), dtype=np.uint8))

    def predict(self, bgr):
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
