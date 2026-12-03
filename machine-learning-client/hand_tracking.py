
"""Find hand landmarks in an image using MediaPipe."""

import io
from pathlib import Path

import mediapipe as mp
import numpy as np
from PIL import Image


MODEL_PATH = Path(__file__).resolve().parent / "models" / "hand_landmarker.task"


def detect_hand(image_bytes):
    """Return 21 hand landmarks, or None."""

    # Open uploaded image and convert to RGB
    with Image.open(io.BytesIO(image_bytes)) as image:
        rgb_image = image.convert("RGB")

        # Create a contiguous uint8 NumPy array
        image_array = np.ascontiguousarray(
            np.array(rgb_image, dtype=np.uint8)
        )

    # Convert to MediaPipe image
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=image_array,
    )

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=1,
    )

    with mp.tasks.vision.HandLandmarker.create_from_options(
        options
    ) as landmarker:
        result = landmarker.detect(mp_image)

    if not result.hand_landmarks:
        return None

    return result.hand_landmarks[0]
