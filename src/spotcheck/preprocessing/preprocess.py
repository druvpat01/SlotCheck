"""Turn any image into model input. Training and the app both use this file."""
import json
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

IMAGE_SIZE = 128
STATS_FILE = Path(__file__).with_name("normalization.json")    # made by stats.py

def load_rgb(source):
    """Open a file path or raw bytes. Return an upright RGB image."""
    if isinstance(source, bytes):
        source = BytesIO(source)
    with Image.open(source) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


def to_array(img):
    """Resize to 128x128 and scale the pixels from 0-255 to 0-1."""
    img = img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255


def load_stats():
    """Read the training-set mean and std, one number per colour channel."""
    stats = json.loads(STATS_FILE.read_text())
    return np.array(stats["mean"], np.float32), np.array(stats["std"], np.float32)


def normalize(x, mean, std):
    """Shift and scale each channel to mean 0 and std 1 over the training set."""
    return (x - mean) / std


def preprocess(source, mean, std):
    """The one function that everybody calls."""
    return normalize(to_array(load_rgb(source)), mean, std)