"""Predict ASL signs using a pretrained ONNX model."""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_PATH = MODEL_DIR / "mlp_asl.onnx"
LABELS_PATH = MODEL_DIR / "mlp_classes.json"


with LABELS_PATH.open(encoding="utf-8") as file:
    LABELS = json.load(file)


session = ort.InferenceSession(
    str(MODEL_PATH),
    providers=["CPUExecutionProvider"],
)


def predict(landmarks):
    """Predict an ASL sign from 21 MediaPipe landmarks."""

    if len(landmarks) != 21:
        raise ValueError("Expected 21 hand landmarks")

    points = np.array(
        [[p.x, p.y, p.z] for p in landmarks],
        dtype=np.float32,
    )

    # Center on the wrist.
    points = points - points[0]

    # Normalize by the wrist-to-middle-finger-base distance.
    scale = np.linalg.norm(points[9])

    if scale < 1e-8:
        raise ValueError("Invalid hand landmark scale")

    points = points / scale
    features = points.reshape(1, 63).astype(np.float32)

    # Run the ONNX model.
    input_name = session.get_inputs()[0].name

    logits = session.run(
        None,
        {input_name: features},
    )[
        0
    ][0]

    # Convert raw model scores into softmax scores.
    probabilities = np.exp(logits - np.max(logits))
    probabilities = probabilities / np.sum(probabilities)

    best = int(np.argmax(probabilities))

    return {
        "label": LABELS[best],
        "confidence": round(
            float(probabilities[best]),
            4,
        ),
    }
