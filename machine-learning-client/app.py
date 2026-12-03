"""Flask API for ASL letter recognition."""

from flask import Flask, jsonify, request
from PIL import UnidentifiedImageError

from classifier import predict
from hand_tracking import detect_hand

app = Flask(__name__)

CONFIDENCE_THRESHOLD = 0.6
ALPHABET = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024


@app.get("/health")
def health():
    """Check whether the ML service is running."""
    return jsonify({"status": "ok"})


@app.post("/predict")
def predict_sign():
    """Recognize an ASL letter from an uploaded image."""

    image = request.files.get("image")

    if image is None:
        return jsonify({"error": "Missing image file"}), 400

    image_bytes = image.read()

    if not image_bytes:
        return jsonify({"error": "Empty image file"}), 400

    try:
        landmarks = detect_hand(image_bytes)
    except (ValueError, OSError, UnidentifiedImageError):
        return jsonify({"error": "Invalid image file"}), 400

    if landmarks is None:
        return jsonify(
            {
                "label": None,
                "confidence": 0.0,
                "reason": "no_hand",
            }
        )

    try:
        result = predict(landmarks)
    except ValueError:
        return jsonify(
            {
                "label": None,
                "confidence": 0.0,
                "reason": "low_confidence",
            }
        )

    label = result["label"]
    confidence = float(result["confidence"])

    # Reject numbers and unsupported classifications.
    if label not in ALPHABET:
        return jsonify(
            {
                "label": None,
                "confidence": confidence,
                "reason": "unsupported_sign",
            }
        )

    if confidence < CONFIDENCE_THRESHOLD:
        return jsonify(
            {
                "label": None,
                "confidence": confidence,
                "reason": "low_confidence",
            }
        )

    return jsonify(
        {
            "label": label,
            "confidence": confidence,
        }
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
