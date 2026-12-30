"""Draw training images before and after preprocessing."""
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from spotcheck.paths import FINAL, PREPROCESSING_REPORTS
from spotcheck.preprocessing.preprocess import load_rgb, to_array
        


def main(n=8):
    df = pd.read_csv(FINAL, dtype={"time": str})
    train = df[(df["split"] == "train") & (df["status"] == "ok")]
    narrow = train[train["width"] < train["height"]].head(1)     # one that is not square
    sample = pd.concat([narrow, train.sample(n - 1, random_state=0)])

    fig, axes = plt.subplots(2, n, figsize=(1.8 * n, 4.2))
    for (top, bottom), row in zip(axes.T, sample.itertuples()):
        with Image.open(row.path) as img:
            top.imshow(img)
            top.set_title(f"{img.width}x{img.height} {img.mode}", fontsize=8)
        x = to_array(load_rgb(row.path))
        bottom.imshow(x)
        bottom.set_title(f"{x.shape[1]}x{x.shape[0]}  {x.min():.2f}-{x.max():.2f}",
                         fontsize=8)
        print(f"{row.file:32} {x.shape} {x.dtype} "
              f"min {x.min():.2f} max {x.max():.2f} mean {x.mean():.2f}")
    for ax in axes.ravel():
        ax.axis("off")

    out = PREPROCESSING_REPORTS / "before_after.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", dpi=130)
    print("Saved", out)


if __name__ == "__main__":
    main()