"""Flask web app for ASL alphabet picture-to-text."""

import os
from datetime import datetime, timezone

import requests
from flask import Flask, current_app, render_template, request, redirect, url_for, flash
from pymongo import MongoClient
from pymongo.errors import PyMongoError
from flask_login import (
    LoginManager,
    UserMixin,
    login_user,
    logout_user,
    login_required,
    current_user,
)
from werkzeug.security import generate_password_hash, check_password_hash
from bson.objectid import ObjectId
from bson.errors import InvalidId
from pymongo.errors import PyMongoError

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif"}


def create_app(test_config=None):
    """Build the Flask application."""
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024
    app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "dev-only-change-me")
    app.config["MONGO_URI"] = os.environ.get(
        "MONGO_URI", "mongodb://localhost:27017/app"
    )
    if test_config:
        app.config.update(test_config)
    if "MONGO_CLIENT" not in app.config:
        app.config["MONGO_CLIENT"] = MongoClient(
            app.config["MONGO_URI"],
            serverSelectionTimeoutMS=2000,
        )

    # confirm connection
    try:
        app.config["MONGO_CLIENT"].admin.command("ping")
        print("CONNECTED TO MONGODB SUCCESSFULLY!")
    except Exception as e:
        print(f"MONGODB CONNECTION FAILED: {e}")

    # flask-login set up
    login_manager = LoginManager()
    login_manager.init_app(app)
    login_manager.login_view = "login"

    @login_manager.user_loader
    def load_user(user_id):
        """Retrieve user from db."""
        try:
            document = users_collection().find_one({"_id": ObjectId(user_id)})
        except (InvalidId, PyMongoError):
            return None
        return User(document) if document else None

    with app.app_context():
        try:
            users_collection().create_index("username", unique=True)
        except PyMongoError:
            pass

    @app.route("/login", methods=["GET", "POST"])
    def login():
        """Log in or create the account if the username is new & password is incorrect."""
        if request.method == "POST":
            username = request.form.get("username", "").strip()
            password = request.form.get("password", "")
            if not username or not password:
                flash("Username and password are required.")
                return render_template("login.html")

            try:
                document = users_collection().find_one({"username": username})
                if document is None:
                    # new username makes it create the account (combining login/create acc pages)
                    result = users_collection().insert_one(
                        {
                            "username": username,
                            "password_hash": generate_password_hash(password),
                        }
                    )
                    document = {"_id": result.inserted_id, "username": username}
                elif not check_password_hash(document["password_hash"], password):
                    flash("Incorrect password.")
                    return render_template("login.html")
            except PyMongoError:
                flash("Could not reach the database.")
                return render_template("login.html")
            login_user(User(document))
            return redirect(url_for("index"))
        return render_template("login.html")

    @app.get("/logout")
    @login_required
    def logout():
        """Log the user out."""
        logout_user()
        return redirect(url_for("login"))

    @app.get("/")
    @login_required
    def index():
        """Show the upload page and the newest translation."""
        return render_index()

    @app.post("/translate")
    @login_required
    def translate():
        """Store a letter for an uploaded handshape photo."""
        image = request.files.get("image")
        if image is None or not image.filename:
            return render_index(error="Choose an image first.", status=400)

        filename = os.path.basename(image.filename)
        extension = os.path.splitext(filename)[1].lower()
        if extension not in ALLOWED_EXTENSIONS:
            return render_index(
                error="Upload a JPG, PNG, WEBP, or GIF.",
                status=400,
            )

        image_bytes = image.read()
        if not image_bytes:
            return render_index(error="That file is empty.", status=400)

        result = classify_image(image_bytes, filename)
        saved = save_translation(filename, result)
        if saved is None:
            return render_index(
                error="Could not reach the database.",
                status=500,
            )
        return render_index(latest=saved)

    @app.get("/history")
    @login_required
    def history():
        """Show saved translations."""
        try:
            rows = load_history()
        except PyMongoError:
            return (
                render_template(
                    "history.html",
                    rows=[],
                    error="Could not reach the database.",
                ),
                500,
            )
        return render_template("history.html", rows=rows, error=None)

    @app.errorhandler(413)
    def too_large(_error):
        """Reject uploads over the size limit."""
        return render_index(
            error="Image must be 5 MB or smaller.",
            status=413,
        )

    return app


def render_index(error=None, latest=None, status=200):
    """Render the upload page."""
    if latest is None:
        latest = safe_latest()
    page = render_template("index.html", latest=latest, error=error)
    return page, status


def safe_latest():
    """Return the newest translation, or None if the database is down."""
    try:
        rows = load_history()
    except PyMongoError:
        return None
    if not rows:
        return None
    return rows[0]


def collection():
    """Return the translations collection."""
    mongo = current_app.config["MONGO_CLIENT"]
    return mongo["asltranslationapp"]["translations"]


def current_user_id():
    """Return the logged-in user's id, or None if nobody is logged in."""
    return getattr(current_user, "id", None)


# user class and user collection (for flask-login/accounts)
def users_collection():
    """Return the users collection."""
    mongo = current_app.config["MONGO_CLIENT"]
    return mongo["asltranslationapp"]["users"]


class User(UserMixin):
    """Wraps a Mongo user document for Flask-Login."""

    def __init__(self, document):
        self.id = str(document["_id"])
        self.username = document["username"]


def load_history():
    """Return recent translations, newest first, sorted by logged-in acc"""
    cursor = (
        collection()
        .find({"user_id": current_user_id()})
        .sort("created_at", -1)
        .limit(50)
    )
    return [serialize(document) for document in cursor]


def save_translation(filename, result):
    """Store a translation for the logged-in user."""
    document = {
        "user_id": current_user_id(),
        "letter": result["letter"],
        "confidence": result["confidence"],
        "filename": filename,
        "created_at": datetime.now(timezone.utc),
        "error": result.get("error"),
    }

    try:
        collection().insert_one(document)
    except PyMongoError:
        return None

    return serialize(document)


def serialize(document):
    """Turn a Mongo document into template fields."""
    created = document.get("created_at")
    if isinstance(created, datetime):
        stamp = created.strftime("%Y-%m-%d %H:%M UTC")
    else:
        stamp = created or ""
    return {
        "letter": document.get("letter") or "?",
        "confidence_label": format_confidence(document.get("confidence")),
        "filename": document.get("filename") or "",
        "created_at": stamp,
        "error": document.get("error"),
    }


def format_confidence(value):
    """Format a 0 to 1 score as a percent."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if number <= 0:
        return "n/a"
    return f"{round(number * 100)}%"


def classify_image(image_bytes, filename):
    """Ask the ML client for a letter. Never raises."""
    # accesing app.py (MLC)
    url = os.environ.get("ML_CLIENT_URL", "http://ml-client:8000/predict")
    try:
        response = requests.post(
            url,
            files={"image": (filename, image_bytes, "application/octet-stream")},
            timeout=10,
        )
        response.raise_for_status()
        payload = response.json()
        letter = str(payload.get("letter") or payload.get("label") or "?")[:1].upper()
        if not letter.isalpha():
            letter = "?"
        confidence = float(payload.get("confidence", 0))
    except (requests.RequestException, ValueError, TypeError, AttributeError):
        return {
            "letter": "?",
            "confidence": 0.0,
            "error": "Recognizer is not available yet.",
        }

    # turn MLC services reason into message the page can show
    messages = {
        "no_hand": "No hand detected.",
        "low_confidence": "Not sure. Try a clearer photo.",
    }
    return {
        "letter": letter,
        "confidence": confidence,
        "error": messages.get(payload.get("reason")),
    }


if __name__ == "__main__":
    create_app().run(host="0.0.0.0", port=5000)
