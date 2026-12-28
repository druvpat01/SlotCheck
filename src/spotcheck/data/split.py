import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image

from spotcheck.paths import MANIFEST as IN
from spotcheck.paths import SPLIT as OUT
from spotcheck.paths import SPLIT_REPORTS

HIDDEN_CAMERAS = [1, 7]
MAX_DIST = 2          # fingerprints differing in 0-2 of 64 bits = near duplicate

DAYS = {
    "train": ["2015-11-12", "2015-11-20", "2015-11-21", "2015-11-22", "2015-11-25",
              "2015-11-27", "2015-12-10", "2016-01-12", "2016-01-13", "2016-01-14"],
    "val": ["2015-11-29", "2015-12-03", "2015-12-17", "2015-12-22"],
    "calib": ["2015-11-16", "2016-01-08", "2016-01-09", "2016-01-15"],
    "test_new_day": ["2015-12-18", "2015-12-19", "2016-01-16", "2016-01-18", "2016-02-12"],
}


def assign_split(df):
    """Part A: give every image a split, using its day and camera."""
    day_to_split = {day: name for name, days in DAYS.items() for day in days}
    split = df["day"].map(day_to_split)
    if split.isna().any():
        raise ValueError(f"Days with no split: {df['day'][split.isna()].unique()}")

    hidden = df["camera"].isin(HIDDEN_CAMERAS)
    on_test_day = split == "test_new_day"
    split[hidden & on_test_day] = "test_new_camera"
    split[hidden & ~on_test_day] = "unused_camera"
    return split


def fingerprint(path):
    """Part B: turn an image into one 64-bit number (called a dHash)."""
    with Image.open(path) as img:
        small = np.asarray(img.convert("L").resize((9, 8)), dtype=np.int16)
    bits = small[:, 1:] > small[:, :-1]        # is each pixel brighter than its left one?
    return np.packbits(bits.ravel()).view(np.uint64)[0]


def find_leaky_train(split, prints):
    """Part C: find training images that nearly match an evaluation image."""
    is_eval = split.isin(["val", "calib", "test_new_day", "test_new_camera"]).to_numpy()
    eval_rows = np.where(is_eval)[0]
    pairs = []
    for i in np.where(split == "train")[0]:
        dist = np.bitwise_count(prints[eval_rows] ^ prints[i])   # how many bits differ
        j = dist.argmin()
        if dist[j] <= MAX_DIST:
            pairs.append((i, eval_rows[j]))
    return pairs


def save_pairs(df, pairs, out=SPLIT_REPORTS / "duplicate_pairs.png", n=10):
    """Draw removed training images (top) above their match (bottom)."""
    if not pairs:
        return
    picks = np.random.default_rng(0).permutation(len(pairs))[:n]
    fig, axes = plt.subplots(2, len(picks), figsize=(2 * len(picks), 4), squeeze=False)
    for col, p in enumerate(picks):
        for row, idx in enumerate(pairs[p]):
            axes[row, col].imshow(Image.open(df["path"].iloc[idx]))
            axes[row, col].axis("off")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)


def main():
    df = pd.read_csv(IN, dtype={"time": str})
    df["split"] = assign_split(df)

    print("Making fingerprints, this takes a few minutes...")
    prints = np.array([fingerprint(p) for p in df["path"]], dtype=np.uint64)

    pairs = find_leaky_train(df["split"], prints)
    save_pairs(df, pairs)
    df.loc[df.index[[i for i, _ in pairs]], "split"] = "unused_duplicate"
    df.to_csv(OUT, index=False)

    names = df["label"].map({0: "free", 1: "busy"})
    print("Training images removed as near duplicates:", len(pairs))
    print(pd.crosstab(df["split"], names, margins=True))
    print(pd.crosstab(df["split"], df["weather"]))


if __name__ == "__main__":
    main()
