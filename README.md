[![Web app tests](https://github.com/software-students-fall2026/containerized-app-exercise-team2.4/actions/workflows/web-app-test.yml/badge.svg)](https://github.com/software-students-fall2026/containerized-app-exercise-team2.4/actions/workflows/web-app-test.yml)
[![Machine learning client checks](https://github.com/software-students-fall2026/containerized-app-exercise-team2.4/actions/workflows/lint.yml/badge.svg)](https://github.com/software-students-fall2026/containerized-app-exercise-team2.4/actions/workflows/lint.yml)

# ASL Alphabet Picture to Text

Take a photo of one American Sign Language letter and read the letter back. The site accepts a JPG, PNG, WEBP, or GIF, or a picture from the webcam. A hand-landmark model turns the picture into a letter A–Z when it is confident enough, and each account keeps its own history.

The web app is a Flask site. It stores accounts and translations in MongoDB. The machine learning service finds one hand with MediaPipe and classifies the landmarks with a local ONNX model. Docker Compose runs MongoDB, the web app, and the machine learning service together.

## Team

- [Sienna Maguire](https://github.com/SiennaSSM)
- [Elton Yu](https://github.com/elbow74)
- [Sai Shettar](https://github.com/saishettar)
- [Marco Gulino](https://github.com/MarcoHGulino)

## Run the app

Install [Docker Desktop](https://www.docker.com/products/docker-desktop/) on macOS or Windows, or Docker Engine with the Compose plugin on Linux. Then, from the repository root:

```bash
cp .env.example .env
docker compose up --build
```

On Windows Command Prompt, create the env file with `copy .env.example .env` instead of `cp`.

Open [http://localhost:5000](http://localhost:5000). On macOS, port 5000 is often already taken by AirPlay Receiver. If Compose reports that the address is in use, set `WEB_PORT=5001` in `.env`, run Compose again, and open [http://localhost:5001](http://localhost:5001).

Stop the app with Ctrl+C. To remove the containers, run `docker compose down`.

Sign in with any username and password. A username that is not already stored creates the account. Upload one clear photo of a single letter handshape and press **Translate**. The camera buttons work on localhost. A recognized letter appears on the page and in History. The page names the problem when no hand is found, the picture is uncertain, or the result is not a letter.

## Configuration

`.env` stays out of git. `.env.example` is the committed sample. Copy it to `.env` in the repository root, next to `compose.yaml`.

| Variable | Purpose |
| --- | --- |
| `SECRET_KEY` | Signs the login session. Replace the sample value with a private string before anyone else uses your deployment. |
| `WEB_PORT` | Port on your machine that forwards to the web app. The app inside the container still listens on 5000. |
| `MONGO_URI` | Sample Atlas connection string. Docker Compose does not use this value. It points the web app at the MongoDB container. |

Generate a secret key with:

```bash
python3 -c "import secrets; print(secrets.token_hex(32))"
```

Put the printed value after `SECRET_KEY=` in `.env`. Do not commit `.env`.

No starter data is required. On startup the web app creates a unique index on `username`. The first sign-in creates the `users` collection, and the first saved letter creates the `translations` collection. Both live in the `asltranslationapp` database inside the Compose MongoDB volume.

## Tests and lint

The web app badge runs `web-app-test.yml`: pytest on Python 3.11 with coverage required at 80 percent. The machine learning client badge runs `lint.yml`: pylint and black for the machine learning client on Python 3.10. That same workflow also lints the web app on Python 3.11.

To run the web app tests locally, install Python 3.11 and pipenv, then:

```bash
cd web-app
pipenv sync --dev
pipenv run pytest --cov=app --cov-report=term-missing --cov-fail-under=80
```