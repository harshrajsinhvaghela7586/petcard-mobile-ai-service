"""
PetCard AI service: turns a pet photo into a 384-number "face print" (embedding).

  POST /embed   body = the image bytes (Content-Type: image/jpeg|png|webp)  or multipart field "image"
                header  X-API-Key: <AI_SERVICE_KEY>
                ->  { "embedding": [384 floats, length 1], "dim": 384, "model": "...", "quality": {...} }
  GET  /health  -> { "ok": true, "model": "...", "dim": 384 }

Model: DINOv2-small (Meta, Apache-2.0), run with ONNX Runtime on CPU. No training is needed:
two photos of the same pet give embeddings that are close (cosine similarity), photos of
different pets give embeddings that are far apart. The Node backend stores the vectors and does the matching.
"""
import hmac
import io
import os

import numpy as np
import onnxruntime as ort
from flask import Flask, jsonify, request
from PIL import Image, ImageOps

MODEL_ID = "dinov2-small-cls-v1"
MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(os.path.dirname(__file__), "models", "dinov2-small.onnx"))
API_KEY = os.environ.get("AI_SERVICE_KEY", "")
ALLOW_NO_KEY = os.environ.get("AI_ALLOW_NO_KEY") == "1"  # local development only
MAX_BYTES = int(os.environ.get("MAX_IMAGE_BYTES", str(8 * 1024 * 1024)))
MAX_PIXELS = 40_000_000  # protects against decompression bombs

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES
Image.MAX_IMAGE_PIXELS = MAX_PIXELS

_session = None


def session():
    global _session
    if _session is None:
        if not os.path.exists(MODEL_PATH):
            raise RuntimeError(f"Model file not found: {MODEL_PATH}. Run: python download_model.py")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.environ.get("ORT_THREADS", "2"))
        _session = ort.InferenceSession(MODEL_PATH, sess_options=opts, providers=["CPUExecutionProvider"])
    return _session


def authorised() -> bool:
    if not API_KEY:
        return ALLOW_NO_KEY
    given = request.headers.get("X-API-Key", "")
    return hmac.compare_digest(given.encode(), API_KEY.encode())


def load_image(raw: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(raw))
    img = ImageOps.exif_transpose(img)  # phone photos carry a rotation flag
    return img.convert("RGB")


def preprocess(img: Image.Image) -> np.ndarray:
    """Shorter side -> 224, centre-crop 224x224 (the app already sends a square crop of the pet's face)."""
    w, h = img.size
    scale = 224 / min(w, h)
    img = img.resize((max(224, round(w * scale)), max(224, round(h * scale))), Image.BICUBIC)
    w, h = img.size
    left, top = (w - 224) // 2, (h - 224) // 2
    img = img.crop((left, top, left + 224, top + 224))
    arr = (np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD
    return arr.transpose(2, 0, 1)[None]


def sharpness(img: Image.Image) -> float:
    """Variance of the Laplacian on a 224px grey copy: low = blurry."""
    g = np.asarray(ImageOps.grayscale(img.resize((224, 224))), dtype=np.float32)
    lap = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4 * g[1:-1, 1:-1]
    return float(lap.var())


@app.get("/health")
def health():
    return jsonify(ok=True, model=MODEL_ID, dim=384, ready=os.path.exists(MODEL_PATH))


@app.post("/embed")
def embed():
    if not authorised():
        return jsonify(error="unauthorised"), 401
    raw = None
    if request.files.get("image"):
        raw = request.files["image"].read()
    else:
        raw = request.get_data()
    if not raw:
        return jsonify(error="no image"), 400
    try:
        img = load_image(raw)
    except Exception:
        return jsonify(error="not a readable image"), 400
    w, h = img.size
    if min(w, h) < 64:
        return jsonify(error="image too small"), 400
    out = session().run(None, {"pixel_values": preprocess(img)})[0]
    vec = out[0, 0].astype(np.float32)  # CLS token
    vec = vec / (np.linalg.norm(vec) + 1e-12)
    sharp = sharpness(img)
    return jsonify(
        embedding=[round(float(x), 6) for x in vec],
        dim=int(vec.shape[0]),
        model=MODEL_ID,
        quality={"width": w, "height": h, "sharpness": round(sharp, 1), "blurry": sharp < 25.0},
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
