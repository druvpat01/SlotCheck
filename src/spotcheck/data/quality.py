import hashlib
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from spotcheck.paths import CORRECTIONS, QUALITY_REPORTS
from spotcheck.paths import FINAL as OUT
from spotcheck.paths import SPLIT as IN

BLANK_CONTRAST = 2.0      # below this, the image is one flat colour
MIN_SIDE = 32             # smaller than this has too little detail
MIN_BRIGHTNESS = 15.0     # darker than this: nobody can see what is there


def measure(path):
    """Part A: open one image and measure it."""
    data = Path(path).read_bytes()
    result = {"path": path, "sha256": hashlib.sha256(data).hexdigest()}
    try:
        with Image.open(BytesIO(data)) as img:
            result.update(width=img.width, height=img.height, mode=img.mode)
            grey = np.asarray(img.convert("L").resize((128, 128)), dtype=np.float32)
    except OSError:
        return result                      # unreadable: measurements stay empty
    # Laplacian: how different is each pixel from its 4 neighbours? // finds  blurry images
    lap = (grey[:-2, 1:-1] + grey[2:, 1:-1] + grey[1:-1, :-2] + grey[1:-1, 2:]
           - 4 * grey[1:-1, 1:-1])
    result.update(brightness=grey.mean(), contrast=grey.std(), sharpness=lap.var())
    return result


def apply_corrections(df, fixes):
    """Replace labels that we proved wrong. The original files stay untouched."""
    if fixes["file"].duplicated().any():
        raise ValueError("The same file is corrected twice")
    df = df.copy()
    for fix in fixes.itertuples():
        match = df["file"] == fix.file
        if match.sum() != 1:
            raise ValueError(f"Expected 1 image, found {match.sum()}: {fix.file}")
        if df.loc[match, "label"].item() != fix.old:
            raise ValueError(f"Old label does not match: {fix.file}")
        df.loc[match, "label"] = fix.new
    print("Labels corrected:", len(fixes))
    return df


def assign_status(df):
    """Part B: decide which images are broken. Everything else stays 'ok'."""
    status = pd.Series("ok", index=df.index)

    # Exactly the same file, but labelled free once and busy once
    conflict = df.groupby("sha256")["label"].transform("nunique") > 1
    status[conflict] = "label_conflict"
    status[df[["width", "height"]].min(axis=1) < MIN_SIDE] = "too_small"
    # status[df["contrast"] < BLANK_CONTRAST] = "blank"
    status[df["brightness"] < MIN_BRIGHTNESS] = "too_dark"
    status[df["contrast"].isna()] = "unreadable"
    return status


def save_gallery(df, out=QUALITY_REPORTS / "quality_gallery.png", n=10):
    """Part C: draw the most suspicious images, so that you can judge them."""
    ok = df[df["status"] == "ok"]
    busy = ok[ok["label"] == 1]
    rows = {
        "removed: brightest of the too dark": (
            df[df["status"] == "too_dark"].nlargest(n, "brightness"), "brightness"),
        "kept: lowest contrast": (ok.nsmallest(n, "contrast"), "contrast"),
        "kept: darkest": (ok.nsmallest(n, "brightness"), "brightness"),
        "kept: brightest": (ok.nlargest(n, "brightness"), "brightness"),
        "kept: least sharp, busy only": (busy.nsmallest(n, "sharpness"), "sharpness"),
    }
    fig, axes = plt.subplots(len(rows), n, figsize=(1.6 * n, 2 * len(rows)))
    for ax in axes.ravel():
        ax.axis("off")
    for line, (title, (part, column)) in zip(axes, rows.items()):
        line[0].text(0, 1.3, title, transform=line[0].transAxes, weight="bold")
        for ax, (_, r) in zip(line, part.iterrows()):
            ax.imshow(Image.open(r["path"]).convert("RGB"))
            word = "busy" if r["label"] == 1 else "free"
            ax.set_title(f"{word} {r[column]:.1f}", fontsize=8)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")


def main():
    df = pd.read_csv(IN, dtype={"time": str})
    df = apply_corrections(df, pd.read_csv(CORRECTIONS))
    print("Measuring images, this takes a few minutes...")

    with ProcessPoolExecutor() as pool:        # uses all CPU cores
        measured = pd.DataFrame(pool.map(measure, df["path"], chunksize=500))

    df = df.merge(measured, on="path", validate="one_to_one")
    df["status"] = assign_status(df)
    df.to_csv(OUT, index=False)
    save_gallery(df)

    names = df["label"].map({0: "free", 1: "busy"})
    print("\nStatus by label:\n", pd.crosstab(df["status"], names))
    print("\nStatus by split:\n", pd.crosstab(df["split"], df["status"]))
    print("\nColour modes:\n", df["mode"].value_counts())
    columns = ["width", "height", "brightness", "contrast", "sharpness"]
    print("\nSpread of values:\n",
          df[columns].quantile([0, 0.01, 0.05, 0.5, 0.95, 0.99, 1]).round(1))
    bad = df[df["status"] != "ok"]
    if len(bad):
        print("\nWhere the bad images are:\n",
              bad.groupby(["day", "camera", "status"]).size())


if __name__ == "__main__":
    main()
