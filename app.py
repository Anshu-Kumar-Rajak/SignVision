from pathlib import Path
import uuid

import cv2
import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename

from src.config import IMG_SIZE, MODEL_DIR, CLASS_NAMES

ROOT_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = ROOT_DIR / "static" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "traffic_sign_cnn.keras"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB upload limit
_model = None


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def get_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Trained model not found: {MODEL_PATH}. Copy your .keras model into the models folder."
            )
        _model = tf.keras.models.load_model(MODEL_PATH)
    return _model


def prepare_image(image_path):
    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError("Could not read this image. Please upload a valid JPG or PNG.")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(
        image_rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST
    )
    normalized = resized.astype(np.float32) / 255.0
    return np.expand_dims(normalized, axis=0)


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None
    image_url = None

    if request.method == "POST":
        file = request.files.get("image")
        if not file or not file.filename:
            error = "Please choose a traffic sign image first."
        elif not allowed_file(file.filename):
            error = "Please upload a JPG, JPEG, PNG, or WEBP image."
        else:
            safe_name = secure_filename(file.filename)
            extension = Path(safe_name).suffix.lower()
            saved_name = f"{uuid.uuid4().hex}{extension}"
            saved_path = UPLOAD_DIR / saved_name
            file.save(saved_path)
            image_url = f"/static/uploads/{saved_name}"

            try:
                model = get_model()
                batch = prepare_image(saved_path)
                probabilities = model.predict(batch, verbose=0)[0]
                best_ids = np.argsort(probabilities)[-3:][::-1]
                class_id = int(best_ids[0])
                result = {
                    "class_id": class_id,
                    "name": CLASS_NAMES[class_id],
                    "confidence": float(probabilities[class_id]) * 100,
                    "top3": [
                        {
                            "name": CLASS_NAMES[int(i)],
                            "confidence": float(probabilities[int(i)]) * 100,
                        }
                        for i in best_ids
                    ],
                }
            except Exception as exc:
                error = str(exc)

    return render_template("index.html", result=result, error=error, image_url=image_url)


@app.errorhandler(413)
def file_too_large(_error):
    return render_template(
        "index.html", result=None, image_url=None,
        error="Image is too large. Please upload an image smaller than 5 MB."
    ), 413


if __name__ == "__main__":
    app.run(debug=True)
