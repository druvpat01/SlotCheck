from pathlib import Path

import matplotlib
matplotlib.use("TkAgg")     # changes the backend of matplotlib from agg to tkagg, which allows interactive display

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

IN = Path("data/manifests/cnr_ext_final.csv")
OUT = Path("data/manifests/blind_labels.csv")
KEYS = {"left": "free", "right": "busy", "down": "unsure"}


def pick_images():
    """300 random images, plus 100 that are likely to be difficult."""
    df = pd.read_csv(IN, dtype={"time": str})
    df = df[(df["status"] == "ok") & ~df["split"].str.startswith("unused")]
    random = df.sample(300, random_state=0).assign(group="random")
    rest = df.drop(random.index)
    dark = rest[rest["brightness"] < 30].sample(50, random_state=0)
    soft = rest[rest["label"] == 1].nsmallest(1000, "sharpness")
    soft = soft.drop(dark.index, errors="ignore").sample(50, random_state=0)
    hard = pd.concat([dark, soft]).assign(group="hard")
    both = pd.concat([random, hard]).sample(frac=1, random_state=0)   # shuffle
    return both[["file", "path", "group"]].reset_index(drop=True)


class Labeller:
    def __init__(self):
        if OUT.exists():                       # continue where you stopped
            self.df = pd.read_csv(OUT, dtype={"answer": object})
        else:
            self.df = pick_images()
            self.df["answer"] = None
        self.i = int(self.df["answer"].notna().sum())

        for name in list(plt.rcParams):        # switch off matplotlib's own shortcuts
            if name.startswith("keymap."):
                plt.rcParams[name] = []
        self.fig, self.ax = plt.subplots(figsize=(6, 6.5))
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.show()

    def show(self):
        self.ax.clear()
        self.ax.axis("off")
        if self.i < len(self.df):
            self.ax.imshow(Image.open(self.df["path"][self.i]).convert("RGB"))
            self.ax.set_title(f"{self.i + 1} of {len(self.df)}\n"
                              "LEFT = free   RIGHT = busy   DOWN = unsure   BACKSPACE = undo")
        else:
            self.ax.set_title("Finished! You can close this window.")
        self.fig.canvas.draw_idle()

    def on_key(self, event):
        if event.key in KEYS and self.i < len(self.df):
            self.df.loc[self.i, "answer"] = KEYS[event.key]
            self.i += 1
        elif event.key == "backspace" and self.i > 0:
            self.i -= 1
            self.df.loc[self.i, "answer"] = None
        else:
            return
        self.df.to_csv(OUT, index=False)       # saved after every key press
        self.show()


if __name__ == "__main__":
    labeller = Labeller()
    plt.show()