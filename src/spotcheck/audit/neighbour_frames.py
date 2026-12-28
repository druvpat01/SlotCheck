import matplotlib.pyplot as plt
from PIL import Image

from spotcheck.audit.original_labels import load_with_original_labels
from spotcheck.paths import AUDIT_REPORTS

OUT = AUDIT_REPORTS / "neighbour_frames.png"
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
    df = load_with_original_labels()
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
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", dpi=120)
    print("\nSaved", OUT)


if __name__ == "__main__":
    main()
