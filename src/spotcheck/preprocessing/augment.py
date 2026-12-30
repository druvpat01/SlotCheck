"""Random changes for training images only.

Every function takes a 0-1 float image and a random generator, and returns a
new 0-1 float image. `augment` at the bottom puts them together.
"""
from io import BytesIO

import numpy as np
from PIL import Image, ImageFilter

PAD = 24        # extra border, so that rotating never shows black corners


def to_image(x):
    """ converts a numpy array to PIL image"""
    return Image.fromarray((x * 255).round().astype(np.uint8))


def to_float(img):
    """ converts a PIL image to a numpy array"""
    return np.asarray(img, dtype=np.float32) / 255


# ---------- Geometry: where things are ----------

def horizontal_flip(x, rng):
    """Mirror left to right."""
    return x[:, ::-1].copy()


def perspective_coefficients(source, target):
    """Find the 8 numbers that map each target corner to its source corner.
       A perspective transformation can make an image appear as if it was captured from a slightly different camera angle."""
    rows, values = [], []
    for (u, v), (x, y) in zip(source, target):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        values += [u, v]
    return np.linalg.solve(np.array(rows, float), np.array(values, float))


def warp(x, rng, degrees=10, min_zoom=0.8, tilt=0.05):
    """Crop, rotate and tilt in one go, so the image is blurred only once."""
    size = x.shape[0]
    corners = np.array([[0, 0], [size, 0], [size, size], [0, size]], float)

    side = rng.uniform(min_zoom, 1) * size                    # crop size
    centre = side / 2 + rng.uniform(0, size - side, size=2)   # crop position, center coordinates [x,y] of the crop image
    angle = np.radians(rng.uniform(-degrees, degrees))
    turn = np.array([[np.cos(angle), -np.sin(angle)],
                     [np.sin(angle), np.cos(angle)]])
    source = (corners / size - 0.5) * side @ turn.T + centre
    source += rng.uniform(-tilt, tilt, size=(4, 2)) * size    # move each corner

    padded = np.pad(x, ((PAD, PAD), (PAD, PAD), (0, 0)), mode="reflect")
    coefficients = perspective_coefficients(source + PAD, corners)
    return to_float(to_image(padded).transform(
        (size, size), Image.Transform.PERSPECTIVE, coefficients,
        Image.Resampling.BILINEAR))


# ---------- Light and camera quality ----------

def brightness_contrast(x, rng, amount=0.3):
    """Make the image darker or brighter, and flatter or stronger."""
    brightness, contrast = rng.uniform(1 - amount, 1 + amount, size=2)
    x = x * brightness
    mean = x.mean()
    # The darker pixels become darker and brighter pixels become brighter relative to the mean.
    return np.clip((x - mean) * contrast + mean, 0, 1).astype(np.float32)   # Contrast is adjusted relative to the mean intensity.


def blur(x, rng, max_radius=1.5):
    """Imitate a lens that is out of focus."""
    radius = rng.uniform(0.3, max_radius)
    return to_float(to_image(x).filter(ImageFilter.GaussianBlur(radius)))


def noise(x, rng, max_std=0.05):
    """Imitate the grain of a cheap camera in low light."""
    grain = rng.normal(0, rng.uniform(0.01, max_std), size=x.shape)
    return np.clip(x + grain, 0, 1).astype(np.float32)


def jpeg(x, rng, min_quality=30):
    """Save as a low-quality JPEG in memory, then open it again."""
    buffer = BytesIO()
    to_image(x).save(buffer, format="JPEG", quality=int(rng.integers(min_quality, 91)))
    with Image.open(buffer) as img:
        return to_float(img)


# ---------- Blocked view ----------

def random_erase(x, rng, min_area=0.02, max_area=0.15):
    """Cover one rectangle with a random colour, like a pole or a branch."""
    size = x.shape[0]
    area = rng.uniform(min_area, max_area) * size ** 2
    ratio = np.exp(rng.uniform(np.log(1 / 3), np.log(3)))     # height / width
    height = int(round(np.sqrt(area * ratio)))
    width = int(round(np.sqrt(area / ratio)))
    top = rng.integers(0, size - height + 1)
    left = rng.integers(0, size - width + 1)
    x = x.copy()
    x[top:top + height, left:left + width] = rng.random(3)
    return x


# ---------- All together ----------

STEPS = [                       # (function, how often it is used)
    (horizontal_flip, 0.5),
    (warp, 0.8),
    (brightness_contrast, 0.8),
    (blur, 0.2),
    (noise, 0.3),
    (jpeg, 0.3),
    (random_erase, 0.25),
]


def augment(x, rng):
    """Apply each step with its own probability, in this order."""
    for step, probability in STEPS:
        if rng.random() < probability:
            x = step(x, rng)
    return x