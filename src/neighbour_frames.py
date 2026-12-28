from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

IN = Path("data/manifests/cnr_ext_final.csv")
OUT = Path("reports/neighbour_frames.png")
SUSPECTS = ["S_2016-01-18_16.44_C05_268.jpg", "R_2015-12-22_09.21_C04_225.jpg"]
EACH_SIDE = 3             # how many frames to show before and after


def find_neighbours(df, file, each_side=EACH_SIDE):
    """The same spot on the same day, in time order, around one image."""
    row = df[df["file"] == file].iloc[0]
    same = df[(df["camera"] == row["camera"]) & (df["slot"] == row["slot"])
              & (df["day"] == row["day"])]
    same = same.sort_values("time").reset_index(drop=True)
    i = same.index[same["file"] == file][0]
    return same.iloc[max(0, i - each_side): i + each_side + 1]


def main():
    df = pd.read_csv(IN, dtype={"time": str})
    width = 2 * EACH_SIDE + 1
    fig, axes = plt.subplots(len(SUSPECTS), width, squeeze=False,
                             figsize=(2.6 * width, 3.2 * len(SUSPECTS)))
    for ax in axes.ravel():
        ax.axis("off")
    for line, file in zip(axes, SUSPECTS):
        part = find_neighbours(df, file)
        print(f"\n{file}")
        print(part[["time", "label", "status", "brightness"]].to_string(index=False))
        for ax, (_, r) in zip(line, part.iterrows()):
            suspect = r["file"] == file
            word = "busy" if r["label"] == 1 else "free"
            ax.imshow(Image.open(r["path"]).convert("RGB"))
            ax.set_title(f"{r['time']} {word}" + ("  <-- suspect" if suspect else ""),
                         color="red" if suspect else "black", fontsize=10)
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", dpi=120)
    print("\nSaved", OUT)


if __name__ == "__main__":
    main()