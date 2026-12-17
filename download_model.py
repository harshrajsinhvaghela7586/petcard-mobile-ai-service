"""Downloads the ONNX model (about 85 MB) once. Run:  python download_model.py"""
import hashlib, os, sys, urllib.request

URL = "https://huggingface.co/onnx-community/dinov2-small/resolve/main/onnx/model.onnx"
SHA256 = "f22797eabf810a75e41de68d378541ebea372122b25c4ce3ef25ff618250c20a"
DEST = os.environ.get("MODEL_PATH", os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "dinov2-small.onnx"))

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

if os.path.exists(DEST) and sha(DEST) == SHA256:
    print("Model already present and verified:", DEST); sys.exit(0)
os.makedirs(os.path.dirname(DEST), exist_ok=True)
print("Downloading", URL)
urllib.request.urlretrieve(URL, DEST + ".part")
if sha(DEST + ".part") != SHA256:
    os.remove(DEST + ".part"); sys.exit("Checksum mismatch: the downloaded model is not the expected file.")
os.replace(DEST + ".part", DEST)
print("Model ready:", DEST)
