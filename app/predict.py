import io
import os
import threading

import numpy as np
from PIL import Image, ImageOps
from tensorflow import keras

from denoise_model import denoise_image, sharpen

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_FILES = {
    "ae": os.path.join(BASE_DIR, "models", "generator_ae_best.keras"),
    "gan": os.path.join(BASE_DIR, "models", "generator_gan_last.keras"),
}
MAX_SIDE = 1600   # larger images are shrunk so the CPU finishes in a few seconds

loaded_models = {}
lock = threading.Lock()


def get_model(name):
    if name not in MODEL_FILES:
        raise ValueError("Unknown model: " + name)
    if name not in loaded_models:
        path = MODEL_FILES[name]
        if not os.path.exists(path):
            raise FileNotFoundError("Model file not found: " + path)
        loaded_models[name] = keras.models.load_model(path, compile=False)
    return loaded_models[name]


def denoise_bytes(data, model_name, sharpen_amount):
    img = Image.open(io.BytesIO(data))
    img = ImageOps.exif_transpose(img)
    img = img.convert("RGB")          # grayscale, RGBA and palette images become RGB

    resized = False
    w, h = img.size
    if max(w, h) > MAX_SIDE:
        scale = MAX_SIDE / max(w, h)
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
        resized = True

    arr = np.asarray(img, dtype=np.float32) / 255.0

    with lock:
        model = get_model(model_name)
        out = denoise_image(model, arr)

    if sharpen_amount > 0:
        out = sharpen(out, sharpen_amount)

    out_img = Image.fromarray((out * 255.0 + 0.5).astype(np.uint8))
    buf = io.BytesIO()
    out_img.save(buf, format="PNG")
    return buf.getvalue(), out_img.size, resized
