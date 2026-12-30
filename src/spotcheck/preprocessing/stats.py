"""Measure the mean and std of the training images. Run once."""
import json
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from spotcheck.paths import FINAL, PREPROCESSING_REPORTS
from spotcheck.preprocessing.preprocess import (
    STATS_FILE, load_rgb, load_stats, preprocess, to_array)


def measure(path):
    """Return the mean and the mean of the squares, per channel, for one image."""
    x = to_array(load_rgb(path)).astype(np.float64)
    # the axis 0-height, 1-width, so it returns list of three values corressponding to three RGB channels
    return x.mean(axis=(0, 1)), (x ** 2).mean(axis=(0, 1))      


def combine(measured):
    """Turn the per-image numbers into one mean and std for all pixels."""
    means, squares = map(np.array, zip(*measured))
    mean = means.mean(axis=0)
    std = np.sqrt(squares.mean(axis=0) - mean ** 2)
    return mean, std


def save_histogram(paths, mean, std):
    """Draw the pixel values of some images before and after normalizing."""
    before = np.stack([to_array(load_rgb(p)) for p in paths])
    after = np.stack([preprocess(p, mean, std) for p in paths])
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    for ax, x, title in zip(axes, [before, after], ["before (0-1)", "normalized"]):
        for channel, colour in enumerate(["red", "green", "blue"]):
            ax.hist(x[..., channel].ravel(), bins=64, histtype="step",
                    color=colour, label=colour, density=True)
        ax.set(title=title, xlabel="pixel value", ylabel="density")
        ax.legend()
    out = PREPROCESSING_REPORTS / "normalization.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", dpi=130)
    print("Saved", out)
    print("Sample mean after:", after.mean(axis=(0, 1, 2)).round(2))
    print("Sample std after: ", after.std(axis=(0, 1, 2)).round(2))


def main():
    df = pd.read_csv(FINAL, dtype={"time": str})
    train = df[(df["split"] == "train") & (df["status"] == "ok")]
    print("Training images:", len(train))

    with ProcessPoolExecutor() as pool:
        mean, std = combine(pool.map(measure, train["path"], chunksize=500))

    stats = {"mean": mean.round(4).tolist(), "std": std.round(4).tolist(),
             "images": len(train)}
    STATS_FILE.write_text(json.dumps(stats, indent=2) + "\n")
    print(stats)
    print("Saved", STATS_FILE.name)
    save_histogram(train["path"].sample(500, random_state=0), *load_stats())


if __name__ == "__main__":
    main()