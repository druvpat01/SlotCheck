import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from spotcheck.paths import AUDIT_REPORTS, FINAL


def main():
    df = pd.read_csv(FINAL, dtype={"time": str})
    names = df["label"].map({0: "free", 1: "busy"})

    # Put every image into a brightness band
    edges = [0, 2, 5, 10, 15, 20, 30, 256]
    df["band"] = pd.cut(df["brightness"], edges, right=False)
    print(pd.crosstab(df["band"], names))
    print(pd.crosstab(df["time"].str[:2], df["band"]))

    # Draw each dark band: 5 free images, then 5 busy images
    bands = df["band"].cat.categories[:-1]
    fig, axes = plt.subplots(len(bands), 10, figsize=(16, 2 * len(bands)))
    for line, band in zip(axes, bands):
        for ax in line:
            ax.axis("off")
        line[0].text(0, 1.3, f"brightness {band}", transform=line[0].transAxes, weight="bold")
        for start, label, word in [(0, 0, "free"), (5, 1, "busy")]:
            part = df[(df["band"] == band) & (df["label"] == label)]
            part = part.sample(min(5, len(part)), random_state=0)
            for ax, path in zip(line[start:], part["path"]):
                ax.imshow(Image.open(path).convert("RGB"))
                ax.set_title(word, fontsize=8)
    AUDIT_REPORTS.mkdir(parents=True, exist_ok=True)
    fig.savefig(AUDIT_REPORTS / "dark_bands.png", bbox_inches="tight")


if __name__ == "__main__":
    main()
