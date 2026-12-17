import numpy as np
from scipy.ndimage import gaussian_filter
from tensorflow import keras
from tensorflow.keras import layers


def conv_block(x, filters, stride=1):
    x = layers.Conv2D(filters, 3, strides=stride, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(0.2)(x)
    return x


def build_generator():
    # same architecture as the Kaggle notebook (kept here for the report)
    inp = layers.Input(shape=(None, None, 3))
    e1 = conv_block(inp, 32)
    e2 = conv_block(e1, 64, stride=2)
    e3 = conv_block(e2, 128, stride=2)
    b = conv_block(e3, 256, stride=2)
    d3 = layers.UpSampling2D()(b)
    d3 = conv_block(layers.Concatenate()([d3, e3]), 128)
    d2 = layers.UpSampling2D()(d3)
    d2 = conv_block(layers.Concatenate()([d2, e2]), 64)
    d1 = layers.UpSampling2D()(d2)
    d1 = conv_block(layers.Concatenate()([d1, e1]), 32)
    out = layers.Conv2D(3, 3, padding="same", activation="sigmoid")(d1)
    return keras.Model(inp, out, name="generator")


def denoise_image(model, img, tile=128, overlap=16, batch_size=16):
    # img: numpy array H x W x 3 with values 0..1 (RGB)
    # The image is cut into overlapping 128x128 tiles, denoised, and averaged back together.
    h, w, _ = img.shape
    stride = tile - overlap
    if h > tile:
        pad_h = (stride - (h - tile) % stride) % stride
    else:
        pad_h = tile - h
    if w > tile:
        pad_w = (stride - (w - tile) % stride) % stride
    else:
        pad_w = tile - w
    padded = np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode="symmetric")
    ph, pw, _ = padded.shape

    positions = []
    patches = []
    for y in range(0, ph - tile + 1, stride):
        for x in range(0, pw - tile + 1, stride):
            positions.append((y, x))
            patches.append(padded[y:y + tile, x:x + tile])

    out = np.zeros_like(padded)
    count = np.zeros_like(padded)
    for i in range(0, len(patches), batch_size):
        batch = np.stack(patches[i:i + batch_size])
        preds = model(batch, training=False).numpy()
        for j in range(len(preds)):
            y, x = positions[i + j]
            out[y:y + tile, x:x + tile] += preds[j]
            count[y:y + tile, x:x + tile] += 1.0

    out = out / count
    return np.clip(out[:h, :w], 0, 1)


def sharpen(img, amount=0.5, radius=1.0):
    # unsharp mask: add back the difference between the image and a blurred copy
    blur = np.zeros_like(img)
    for c in range(3):
        blur[..., c] = gaussian_filter(img[..., c], radius)
    return np.clip(img + amount * (img - blur), 0, 1)
