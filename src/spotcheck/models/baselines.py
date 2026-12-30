"""Two simple models that every later model has to beat."""
import time
from multiprocessing import Pool

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.color import rgb2gray
from skimage.feature import hog
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from spotcheck.data.dataset import load_split
from spotcheck.evaluation.metrics import scores, scores_by
from spotcheck.paths import BASELINE_REPORTS
from spotcheck.preprocessing.preprocess import load_rgb, to_array

HOG = {"orientations": 9, "pixels_per_cell": (16, 16), "cells_per_block": (2, 2),
       "block_norm": "L2-Hys"}      # L2-Hys: hysteresis, Normalization using L2-norm, followed by limiting the maximum values to 0.2


def hog_features(path):
    """Turn one image into 1,764 numbers that describe its edges."""
    gray = rgb2gray(to_array(load_rgb(path)))
    return hog(gray, **HOG).astype(np.float32)


def extract(df, workers=6):
    """HOG features of many images: one row per image."""
    with Pool(workers) as pool:
        return np.stack(pool.map(hog_features, df["path"], chunksize=64))


def build_models():
    """Both models have the same fit and predict_proba functions."""
    return {
        "majority": DummyClassifier(strategy="prior"),
        "hog_logreg": make_pipeline(
            StandardScaler(), LogisticRegression(alpha=100, max_iter=1000)),
    }


def draw_hog(df, out=BASELINE_REPORTS / "hog_examples.png"):
    """Show what the second model sees: three free spots and three busy ones."""
    rows = pd.concat([df[df["label"] == k].sample(3, random_state=1) for k in (0, 1)])
    fig, axes = plt.subplots(2, 6, figsize=(12, 4.4), layout="constrained")
    for (top, bottom), row in zip(axes.T, rows.itertuples()):
        image = to_array(load_rgb(row.path))
        _, picture = hog(rgb2gray(image), visualize=True, **HOG)
        top.imshow(image)
        top.set_title("busy" if row.label else "free", fontsize=9)
        bottom.imshow(picture, cmap="gray", vmax=np.percentile(picture, 99))
        top.axis("off")
        bottom.axis("off")
    save(fig, out)


def draw_mistakes(df, probs, out=BASELINE_REPORTS / "hog_mistakes.png", n=12):
    """Show the most confident mistakes of each kind."""
    df = df.assign(prob=probs)
    missed = df[(df["label"] == 1) & (df["prob"] < 0.5)].nsmallest(n, "prob")
    alarms = df[(df["label"] == 0) & (df["prob"] >= 0.5)].nlargest(n, "prob")
    fig, axes = plt.subplots(4, n // 2, figsize=(12, 9.5), layout="constrained")
    for ax in axes.ravel():
        ax.axis("off")
    for rows, group in [(axes[:2], missed), (axes[2:], alarms)]:
        for ax, row in zip(rows.ravel(), group.itertuples()):
            ax.imshow(load_rgb(row.path))
            truth = "busy" if row.label else "free"
            ax.set_title(f"{truth}, P(busy)={row.prob:.3f}\ncam {row.camera}, "
                         f"{row.day[5:]} {row.time}", fontsize=8)
    fig.suptitle("Top two rows: busy called free.  Bottom two rows: free called busy.")
    save(fig, out)


def save(fig, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print("Saved", out)


def main():
    train, val = load_split("train"), load_split("val")
    start = time.perf_counter()
    x_train, x_val = extract(train), extract(val)
    print(f"HOG: {x_train.shape[1]} numbers per image, "
          f"{time.perf_counter() - start:.0f} s for {len(train) + len(val)} images")

    results, probs = {}, {}
    for name, model in build_models().items():
        start = time.perf_counter()
        model.fit(x_train, train["label"])
        print(f"{name}: trained in {time.perf_counter() - start:.0f} s")
        probs[name] = model.predict_proba(x_val)[:, 1]       # column 1 = busy
        results[name, "train"] = scores(
            train["label"], model.predict_proba(x_train)[:, 1])
        results[name, "val"] = scores(val["label"], probs[name])

    table = pd.DataFrame.from_dict(results, orient="index")
    table = table.rename_axis(["model", "split"])
    BASELINE_REPORTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(BASELINE_REPORTS / "scores.csv", float_format="%.4f")
    print("\n" + table.round(4).to_string())

    val = val.assign(hour=val["time"].str[:2])
    for column in ["camera", "weather", "hour", "day"]:
        part = scores_by(val, probs["hog_logreg"], column)
        part.to_csv(BASELINE_REPORTS / f"hog_by_{column}.csv", float_format="%.4f")
        print(f"\nhog_logreg on val, by {column}\n" + part.round(3).to_string())

    draw_hog(train)
    draw_mistakes(val, probs["hog_logreg"])


if __name__ == "__main__":
    main()