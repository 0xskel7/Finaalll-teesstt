import os
import tempfile
from flask import Flask, request, jsonify
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import gdown

# إعدادات المسارات
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "my_model.keras")

# رابط الموديل من متغير البيئة
MODEL_URL = os.environ.get("MODEL_URL")

app = Flask(__name__)

def ensure_model():
    """نزّل الموديل إذا مش موجود محليًا"""
    os.makedirs(MODEL_DIR, exist_ok=True)
    if not os.path.exists(MODEL_PATH):
        if not MODEL_URL:
            raise RuntimeError(
                "MODEL_URL environment variable not set! "
                "Use Google Drive share link."
            )
        print("Downloading model from Google Drive...")
        gdown.download(MODEL_URL, MODEL_PATH, quiet=False, fuzzy=True)
        print("Model downloaded!")

# تنزيل الموديل ثم تحميله
ensure_model()
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("Model loaded successfully!")
except Exception as e:
    print("Error loading model:", e)
    raise e

def predict_img_path(img_path: str) -> dict:
    """التنبؤ بصورة وحساب الاحتمال"""
    img = image.load_img(img_path, target_size=(224, 224))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0) / 255.0
    preds = model.predict(x)
    p = float(preds[0][0]) if preds.ndim == 2 else float(preds[0])
    label = "Malignant" if p > 0.5 else "Benign"
    return {"prediction": label, "probability": p}

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        tmp_path = tmp.name
        file.save(tmp_path)

    try:
        result = predict_img_path(tmp_path)
        return jsonify(result)
    finally:
        os.remove(tmp_path)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)
