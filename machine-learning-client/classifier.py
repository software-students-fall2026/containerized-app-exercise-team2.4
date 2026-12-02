from pathlib import Path

import numpy as np
import onnxruntime as ort


# Location of the downloaded ASL model
MODEL_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "mlp_asl.onnx"
)

# All classes supported by the pretrained model
LABELS = list("0123456789") + list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


# Load the model from the local directory
session = ort.InferenceSession(
    str(MODEL_PATH),
    providers=["CPUExecutionProvider"],
)


def predict(landmarks):
    """Predict an ASL sign from 21 MediaPipe landmarks."""

    if len(landmarks) != 21:
        raise ValueError("Expected 21 hand landmarks")

    # Convert the 21 landmarks into numerical coordinates
    pts = np.array(
        [[p.x, p.y, p.z] for p in landmarks],
        dtype=np.float32,
    )

    # Center all landmarks around the wrist
    pts = pts - pts[0]

    # Normalize using the distance from wrist to landmark 9
    scale = np.linalg.norm(pts[9])

    if scale < 1e-8:
        raise ValueError("Invalid hand landmark scale")

    pts = pts / scale

    # Convert 21 sets of coordinates into 63 input values
    features = pts.reshape(1, 63).astype(np.float32)

    # Run the pretrained ONNX model
    input_name = session.get_inputs()[0].name

    logits = session.run(
        None,
        {input_name: features},
    )[0][0]

    # Convert raw scores into softmax probabilities
    probs = np.exp(logits - np.max(logits))
    probs = probs / np.sum(probs)

    # Identify the class with the highest probability
    best = int(np.argmax(probs))

    return {
        "label": LABELS[best],
        "confidence": round(float(probs[best]), 4),
    }
