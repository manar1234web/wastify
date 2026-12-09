from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image, ImageOps
import numpy as np
from skimage.feature import hog
import joblib
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__)
CORS(app)

RECYCLABLE_THRESHOLD = float(os.environ.get("RECYCLABLE_THRESHOLD", "0.85"))
INVERT_PRED = os.environ.get("INVERT_PRED", "0") == "1"

def load_model():
    preferred = os.environ.get("MODEL_FILE", "tree_model.joblib")
    candidates = [preferred, "tree_model.joblib", "svm_model.joblib"]
    seen = set()
    for fname in candidates:
        if not fname or fname in seen:
            continue
        seen.add(fname)
        fpath = os.path.join(BASE_DIR, fname)
        if os.path.exists(fpath):
            return joblib.load(fpath), fname
    return None, None

model, model_name = load_model()
print("النموذج المحمّل:", model_name)

def extract_features(im: Image.Image) -> np.ndarray:
    im = ImageOps.exif_transpose(im)
    rgb = im.convert("RGB").resize((128, 128))
    hsv = np.asarray(rgb.convert("HSV"), dtype=np.float32)
    gray = np.asarray(rgb.convert("L").resize((64, 64)), dtype=np.float32) / 255.0

    h = np.histogram(hsv[..., 0], bins=18, range=(0, 256))[0]
    s = np.histogram(hsv[..., 1], bins=8, range=(0, 256))[0]
    v = np.histogram(hsv[..., 2], bins=8, range=(0, 256))[0]
    colour = np.concatenate([h, s, v]) / (128.0 * 128.0)

    shape = hog(gray, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))
    return np.concatenate([colour, shape]).astype(np.float32)

@app.route("/", methods=["GET"])
def home():
    html_path = os.path.join(BASE_DIR, "index.html")
    if os.path.exists(html_path):
        with open(html_path, "r", encoding="utf-8") as f:
            return f.read(), 200, {"Content-Type": "text/html; charset=utf-8"}
    return "Wastify API is running", 200

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files.get("image") or request.files.get("file")
    if file is None:
        return jsonify({"error": "No image received"}), 400
    if model is None:
        return jsonify({"error": "Model file (.joblib) not found"}), 500

    with Image.open(file.stream) as im:
        feats = extract_features(im).reshape(1, -1)

    raw_pred = int(model.predict(feats)[0])
    recyclable_prob = None

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(feats)[0]
        classes = list(getattr(model, "classes_", [0, 1]))
        if 1 in classes:
            recyclable_prob = float(probs[classes.index(1)])
            pred = 1 if recyclable_prob >= RECYCLABLE_THRESHOLD else 0
        else:
            pred = raw_pred
    else:
        pred = raw_pred

    if INVERT_PRED:
        pred = 1 - pred

    is_recyclable = (pred == 1)
    print(f"[predict] model={model_name} | raw={raw_pred} | prob_1={recyclable_prob} | final={pred} | type={'Recyclable' if is_recyclable else 'Organic'}")

    return jsonify({
        "model": model_name,
        "pred": pred,
        "raw_pred": raw_pred,
        "prob_recyclable": recyclable_prob,
        "type": "Recyclable" if is_recyclable else "Organic",
        "label_ar": "قابل لإعادة التدوير" if is_recyclable else "نفايات عضوية",
        "label_en": "Recyclable" if is_recyclable else "Organic Waste",
    })

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
