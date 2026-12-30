"""Compare our augmentations with torchvision, using the same settings."""
import numpy as np
import torch
from PIL import Image, ImageFilter
from torchvision.transforms.v2 import functional as F

from spotcheck.data.dataset import load_split
from spotcheck.preprocessing.augment import (
    horizontal_flip, perspective_coefficients, to_float, to_image)
from spotcheck.preprocessing.preprocess import (
    load_rgb, load_stats, normalize, to_array)

CORNERS = [[0, 0], [128, 0], [128, 128], [0, 128]]
SOURCE = [[14, 8], [120, 16], [112, 122], [6, 110]]        # a fixed crop and turn


def compare(x):
    """Return {name: (our image, torchvision image)} for one image."""
    t = torch.from_numpy(x.transpose(2, 0, 1).copy())
    mean, std = load_stats()
    dark = np.clip(x * 0.7, 0, 1)
    average = x.mean()
    contrast = np.clip((x - average) * 1.3 + average, 0, 1)
    warped = to_float(to_image(x).transform(
        (128, 128), Image.Transform.PERSPECTIVE,
        perspective_coefficients(SOURCE, CORNERS), Image.Resampling.BILINEAR))
    blurred = to_float(to_image(x).filter(ImageFilter.GaussianBlur(1.0)))
    pairs = {
        "flip": (horizontal_flip(x, None), F.horizontal_flip(t)),
        "normalize": (normalize(x, mean, std),
                      F.normalize(t, mean.tolist(), std.tolist())),
        "brightness x0.7": (dark, F.adjust_brightness(t, 0.7)),
        "contrast x1.3": (contrast, F.adjust_contrast(t, 1.3)),
        "perspective": (warped, F.perspective(t, SOURCE, CORNERS)),
        "blur 1.0": (blurred, F.gaussian_blur(t, [9, 9], [1.0, 1.0])),
    }
    return {name: (ours, theirs.permute(1, 2, 0).numpy())
            for name, (ours, theirs) in pairs.items()}


def main(n=200):
    paths = load_split("train")["path"].sample(n, random_state=0)
    differences = {}
    for path in paths:
        for name, (ours, theirs) in compare(to_array(load_rgb(path))).items():
            differences.setdefault(name, []).append(np.abs(ours - theirs))
    print(f"Difference on {n} images, in pixel levels (0-255):")
    print(f"{'':18}{'average':>9}{'largest':>9}")
    for name, d in differences.items():
        scale = 255 * (load_stats()[1] if name == "normalize" else 1)
        d = np.stack(d) * scale
        print(f"{name:18}{d.mean():9.3f}{d.max():9.3f}")


if __name__ == "__main__":
    main()