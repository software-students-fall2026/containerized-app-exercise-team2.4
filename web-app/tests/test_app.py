"""Tests for the ASL web app."""

import io

import mongomock
import pytest
import requests
from PIL import Image
from pymongo.errors import PyMongoError

from app import classify_image, create_app  # pylint: disable=import-error

# pylint: disable=redefined-outer-name,too-few-public-methods


class FakeResponse:
    """Scripted ML HTTP response."""

    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        """Pretend the request succeeded."""

    def json(self):
        """Return the scripted payload."""
        return self.payload


class BrokenCollection:
    """Collection that always fails."""

    def find(self, *_args, **_kwargs):
        """Fail on read."""
        raise PyMongoError("down")

    def insert_one(self, _document):
        """Fail on write."""
        raise PyMongoError("down")

    def find_one(self, *_args, **_kwargs):
        """Fail on lookup."""
        raise PyMongoError("down")

    def create_index(self, *_args, **_kwargs):
        """Fail on index creation."""
        raise PyMongoError("down")


class BrokenDatabase:
    """Database that returns a broken collection."""

    def __getitem__(self, _name):
        """Return the broken collection."""
        return BrokenCollection()


class BrokenAdmin:
    """Admin database that fails the startup ping."""

    def command(self, *_args, **_kwargs):
        """Fail the ping."""
        raise PyMongoError("down")


class BrokenClient:
    """Mongo client that cannot serve requests."""

    def __init__(self):
        """Store the failing admin handle."""
        self.admin = BrokenAdmin()

    def __getitem__(self, _name):
        """Return the broken database."""
        return BrokenDatabase()


def make_test_image():
    """Create a valid JPEG image for upload tests."""
    buffer = io.BytesIO()
    Image.new("RGB", (10, 10), color="white").save(buffer, format="JPEG")
    buffer.seek(0)
    return buffer


@pytest.fixture
def app():
    """App backed by an in-memory database."""
    return create_app(
        {
            "LOGIN_DISABLED": True,
            "MONGO_CLIENT": mongomock.MongoClient(),
        }
    )


def test_index_is_empty(client):
    """The upload page loads before any translations exist."""
    response = client.get("/")
    assert response.status_code == 200
    assert b"Picture to letter" in response.data
    history = client.get("/history")
    assert b"No translations yet" in history.data


def test_translate_requires_a_file(client):
    """Posting no image is rejected."""
    response = client.post("/translate", data={})
    assert response.status_code == 400
    assert b"Choose an image first." in response.data


def test_translate_rejects_non_images(client):
    """Only image uploads are accepted."""
    payload = {"image": (io.BytesIO(b"hello"), "notes.txt")}
    response = client.post(
        "/translate",
        data=payload,
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    assert b"JPG" in response.data


def test_translate_rejects_an_empty_image(client):
    """An empty file is rejected."""
    payload = {"image": (io.BytesIO(b""), "sign.jpg")}
    response = client.post(
        "/translate",
        data=payload,
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    assert b"empty" in response.data


def test_translate_saves_a_letter(client, monkeypatch):
    """A successful recognition shows up on the page and in history."""

    def fake_classify(_image_bytes, _filename):
        return {"letter": "A", "confidence": 0.5, "error": None}

    monkeypatch.setattr("app.classify_image", fake_classify)
    payload = {"image": (make_test_image(), "folder/sign.JPG")}
    response = client.post(
        "/translate",
        data=payload,
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    assert b'class="letter">A<' in response.data
    home = client.get("/")
    assert b"50%" in home.data
    history = client.get("/history")
    assert history.status_code == 200
    assert b"sign.JPG" in history.data


def test_classify_image_reads_the_ml_response(monkeypatch):
    """The ML JSON letter and confidence are normalized."""

    def fake_post(*_args, **_kwargs):
        return FakeResponse({"letter": "b", "confidence": "0.5"})

    monkeypatch.setattr("app.requests.post", fake_post)
    result = classify_image(b"img", "b.jpg")
    assert result["letter"] == "B"
    assert result["confidence"] == 0.5
    assert result["error"] is None


def test_classify_image_rejects_a_non_letter(monkeypatch):
    """Digits are not alphabet letters."""

    def fake_post(*_args, **_kwargs):
        return FakeResponse({"letter": "9", "confidence": 1})

    monkeypatch.setattr("app.requests.post", fake_post)
    result = classify_image(b"img", "nine.jpg")
    assert result["letter"] == "?"


def test_classify_image_when_ml_is_down(monkeypatch):
    """A connection error becomes a visible fallback."""

    def fake_post(*_args, **_kwargs):
        raise requests.ConnectionError("down")

    monkeypatch.setattr("app.requests.post", fake_post)
    result = classify_image(b"img", "a.jpg")
    assert result["letter"] == "?"
    assert result["error"] == "Recognizer is not available yet."


def test_classify_image_when_ml_returns_garbage(monkeypatch):
    """Non-numeric confidence is treated as a failure."""

    def fake_post(*_args, **_kwargs):
        return FakeResponse({"letter": "C", "confidence": "high"})

    monkeypatch.setattr("app.requests.post", fake_post)
    result = classify_image(b"img", "c.jpg")
    assert result["error"] == "Recognizer is not available yet."


def test_pages_when_database_is_down(monkeypatch):
    """Database errors are shown instead of crashing."""

    def fake_classify(_image_bytes, _filename):
        return {"letter": "A", "confidence": 0.5, "error": None}

    monkeypatch.setattr("app.classify_image", fake_classify)
    application = create_app({"LOGIN_DISABLED": True, "MONGO_CLIENT": BrokenClient()})
    test_client = application.test_client()
    index = test_client.get("/")
    assert index.status_code == 200
    history = test_client.get("/history")
    assert history.status_code == 500
    payload = {"image": (make_test_image(), "sign.jpg")}
    saved = test_client.post(
        "/translate",
        data=payload,
        content_type="multipart/form-data",
    )
    assert saved.status_code == 500
    assert b"Could not reach the database." in saved.data


def test_upload_size_limit():
    """Files over the configured limit are rejected."""
    application = create_app(
        {
            "LOGIN_DISABLED": True,
            "MONGO_CLIENT": mongomock.MongoClient(),
            "MAX_CONTENT_LENGTH": 8,
        }
    )
    test_client = application.test_client()
    payload = {"image": (io.BytesIO(b"0123456789"), "sign.jpg")}
    response = test_client.post(
        "/translate",
        data=payload,
        content_type="multipart/form-data",
    )
    assert response.status_code == 413
    assert b"5 MB" in response.data


def test_translate_rejects_corrupted_image(client):
    """Reject non-image data disguised as a JPEG."""
    response = client.post(
        "/translate",
        data={"image": (io.BytesIO(b"fake image"), "sign.jpg")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    assert b"Invalid or corrupted image" in response.data


def test_failed_translation_not_saved(client, monkeypatch):
    """Failed recognition should not appear in history."""

    def fake_classify(_image_bytes, _filename):
        return {
            "letter": "?",
            "confidence": 0.0,
            "error": "No hand detected.",
            "status": 422,
        }

    monkeypatch.setattr("app.classify_image", fake_classify)
    response = client.post(
        "/translate",
        data={"image": (make_test_image(), "sign.jpg")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 422
    assert b"No hand detected." in response.data
    history = client.get("/history")
    assert b"No translations yet" in history.data


@pytest.mark.parametrize(
    "confidence",
    [-0.5, 1.5, float("nan"), float("inf"), True],
)
def test_invalid_confidence(monkeypatch, confidence):
    """Reject invalid confidence scores."""

    def fake_post(*_args, **_kwargs):
        return FakeResponse({"letter": "A", "confidence": confidence})

    monkeypatch.setattr("app.requests.post", fake_post)
    result = classify_image(b"img", "sign.jpg")
    assert result["error"] is not None
    assert result["letter"] == "?"


@pytest.mark.parametrize("letter", ["ABC", "7", "!", "é"])
def test_invalid_letter(monkeypatch, letter):
    """Reject predictions outside the English alphabet."""

    def fake_post(*_args, **_kwargs):
        return FakeResponse({"letter": letter, "confidence": 0.9})

    monkeypatch.setattr("app.requests.post", fake_post)
    result = classify_image(b"img", "sign.jpg")
    assert result["letter"] == "?"
    assert result["error"] is not None


def test_recognition_timeout(monkeypatch):
    """Handle ML request timeouts."""

    def fake_post(*_args, **_kwargs):
        raise requests.Timeout()

    monkeypatch.setattr("app.requests.post", fake_post)
    result = classify_image(b"img", "sign.jpg")
    assert result["status"] == 504
    assert result["error"] is not None


@pytest.mark.parametrize("reason", ["no_hand", "low_confidence"])
def test_recognition_failure_reason(monkeypatch, reason):
    """Handle expected ML recognition failures."""

    def fake_post(*_args, **_kwargs):
        return FakeResponse({"label": None, "confidence": 0.2, "reason": reason})

    monkeypatch.setattr("app.requests.post", fake_post)
    result = classify_image(b"img", "sign.jpg")
    assert result["status"] == 422
    assert result["error"] is not None


def make_real_client(mongo_client=None):
    """Build an app with login enabled and an in-memory database."""
    application = create_app(
        {
            "TESTING": True,
            "MONGO_CLIENT": mongo_client or mongomock.MongoClient(),
        }
    )
    return application.test_client()


def test_login_page_loads():
    """The login page is public."""
    test_client = make_real_client()
    assert test_client.get("/login").status_code == 200


def test_login_creates_account_then_logs_in():
    """A new username creates an account; the same password logs in again."""
    test_client = make_real_client()
    creds = {"username": "sam", "password": "pw12345"}
    response = test_client.post("/login", data=creds)
    assert response.status_code == 302
    assert test_client.get("/").status_code == 200
    test_client.get("/logout")
    response = test_client.post("/login", data=creds)
    assert response.status_code == 302


def test_login_rejects_wrong_password():
    """An existing username with the wrong password is refused."""
    test_client = make_real_client()
    test_client.post("/login", data={"username": "sam", "password": "pw12345"})
    test_client.get("/logout")
    response = test_client.post("/login", data={"username": "sam", "password": "nope"})
    assert response.status_code == 200
    assert b"Incorrect password" in response.data


def test_login_requires_both_fields():
    """Blank fields show an error instead of creating an account."""
    test_client = make_real_client()
    response = test_client.post("/login", data={"username": "", "password": ""})
    assert response.status_code == 200
    assert b"required" in response.data


def test_history_is_per_user(monkeypatch):
    """Each account only sees its own translations."""

    def fake_classify(_image_bytes, _filename):
        return {"letter": "A", "confidence": 0.5, "error": None}

    monkeypatch.setattr("app.classify_image", fake_classify)
    mongo = mongomock.MongoClient()
    sam = make_real_client(mongo)
    sam.post("/login", data={"username": "sam", "password": "pw12345"})
    sam.post(
        "/translate",
        data={"image": (make_test_image(), "sams.jpg")},
        content_type="multipart/form-data",
    )
    assert b"sams.jpg" in sam.get("/history").data
    alex = make_real_client(mongo)
    alex.post("/login", data={"username": "alex", "password": "pw12345"})
    assert b"sams.jpg" not in alex.get("/history").data
