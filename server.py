"""Wastify API: Flask backend (deployable file; the notebook version cannot run on Render)."""
import os
import numpy as np
import joblib
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from PIL import Image, ImageOps, UnidentifiedImageError
from skimage.feature import hog

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UNCERTAIN_BAND = 0.15              # score within 0.5 +/- 0.15 -> "uncertain"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024        # matches the "10 MB" in the UI
CORS(app)


def load_model():
    for fname in ["svm_model.joblib", "tree_model.joblib"]:
        fpath = os.path.join(BASE_DIR, fname)
        if os.path.exists(fpath):
            return joblib.load(fpath), fname
    return None, None


model, model_name = load_model()
print("Loaded model:", model_name)


def extract_features(im: Image.Image) -> np.ndarray:
    """Identical to the training notebook: 34 HSV-histogram + 324 HOG = 358 features."""
    rgb = im.convert("RGB").resize((128, 128))
    hsv = np.asarray(rgb.convert("HSV"), dtype=np.float32)
    gray = np.asarray(rgb.convert("L").resize((64, 64)), dtype=np.float32) / 255.0
    h = np.histogram(hsv[..., 0], bins=18, range=(0, 256))[0]
    s = np.histogram(hsv[..., 1], bins=8, range=(0, 256))[0]
    v = np.histogram(hsv[..., 2], bins=8, range=(0, 256))[0]
    colour = np.concatenate([h, s, v]) / (128.0 * 128.0)
    shape = hog(gray, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))
    return np.concatenate([colour, shape]).astype(np.float32)


def recyclable_score(m, x):
    """Approximate P(Recyclable). SVM: sigmoid of the distance to the boundary (not a calibrated probability)."""
    if hasattr(m, "decision_function"):
        return float(1 / (1 + np.exp(-2 * float(m.decision_function(x)[0]))))
    return float(m.predict_proba(x)[0, 1])


@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": "Image too large (max 10 MB)"}), 413


@app.route("/", methods=["GET"])
def home():
    if os.path.exists(os.path.join(BASE_DIR, "index.html")):
        return send_from_directory(BASE_DIR, "index.html")
    return "Wastify API is running", 200


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"ok": model is not None, "model": model_name})


@app.route("/predict", methods=["POST"])
def predict():
    file = request.files.get("image") or request.files.get("file")     # the web page sends "file"
    if file is None:
        return jsonify({"error": "No image received"}), 400
    if model is None:
        return jsonify({"error": "Model file (.joblib) not found"}), 500
    try:
        with Image.open(file.stream) as im:
            im = ImageOps.exif_transpose(im)        # phone photos can be stored rotated
            feats = extract_features(im).reshape(1, -1)
    except (UnidentifiedImageError, OSError, ValueError):
        return jsonify({"error": "File is not a valid image"}), 400

    pred = int(model.predict(feats)[0])
    p = recyclable_score(model, feats)
    is_recyclable = (pred == 1)
    return jsonify({
        "model": model_name,
        "pred": pred,
        "type": "Recyclable" if is_recyclable else "Organic",
        "label_ar": "قابل لإعادة التدوير" if is_recyclable else "نفايات عضوية",
        "label_en": "Recyclable" if is_recyclable else "Organic Waste",
        "score": round(p, 3),                       # P(Recyclable), usable for a chart
        "confidence": round(max(p, 1 - p), 3),
        "uncertain": abs(p - 0.5) < UNCERTAIN_BAND,
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
