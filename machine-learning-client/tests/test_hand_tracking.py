
"""Tests for MediaPipe hand detection."""

from io import BytesIO
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image, UnidentifiedImageError

from hand_tracking import detect_hand


def test_no_hand_detected():
    """Return None when no hands are detected."""

    fake_result = MagicMock()
    fake_result.hand_landmarks = []

    fake_detector = MagicMock()
    fake_detector.detect.return_value = fake_result

    manager = MagicMock()
    manager.__enter__.return_value = fake_detector

    image = Image.new("RGB", (100, 100))
    buffer = BytesIO()
    image.save(buffer, format="JPEG")

    with patch(
        "hand_tracking.mp.tasks.vision.HandLandmarker."
        "create_from_options",
        return_value=manager,
    ):
        result = detect_hand(buffer.getvalue())

    assert result is None


def test_invalid_image():
    """Invalid image bytes should raise an error."""

    with pytest.raises(
        (UnidentifiedImageError, OSError, ValueError)
    ):
        detect_hand(b"not a real image")
