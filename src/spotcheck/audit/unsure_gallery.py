import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from spotcheck.paths import AUDIT_REPORTS, FINAL
from spotcheck.paths import BLIND_LABELS as LABELS
from spotcheck.paths import UNSURE_NOTES as NOTES

OUT = AUDIT_REPORTS / "unsure_gallery.png"
COLUMNS = 8


def load_unsure():
    """The images you answered 'unsure', darkest first, numbered from 1."""
    mine = pd.read_csv(LABELS)
    mine = mine.loc[mine["answer"] == "unsure", ["file", "group"]]
    final = pd.read_csv(FINAL, dtype={"time": str})
    df = mine.merge(final, on="file", validate="one_to_one")
    df = df.sort_values(["brightness", "file"]).reset_index(drop=True)
    df.insert(0, "number", df.index + 1)
    return df


def save_gallery(df):
    lines = -(-len(df) // COLUMNS)             # divide and round up
    fig, axes = plt.subplots(lines, COLUMNS, squeeze=False,
                             figsize=(2.4 * COLUMNS, 2.8 * lines))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (_, r) in zip(axes.ravel(), df.iterrows()):
        ax.imshow(Image.open(r["path"]).convert("RGB"))
        ax.set_title(f"#{r['number']}  cam {r['camera']}  {r['time']}\n"
                     f"brightness {r['brightness']:.0f}", fontsize=9)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", dpi=120)
    print("Saved", OUT)


def main():
    df = load_unsure()
    print("Unsure images:", len(df))
    save_gallery(df)
    if NOTES.exists():                         # never overwrite your notes
        print("Kept your existing", NOTES)
    else:
        df[["number", "file"]].assign(reason="").to_csv(NOTES, index=False)
        print("Created", NOTES)


if __name__ == "__main__":
    main()
