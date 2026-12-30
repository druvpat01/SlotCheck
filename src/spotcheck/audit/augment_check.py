"""Draw each augmentation alone, then a grid of 64 fully augmented images."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from spotcheck.paths import FINAL, PREPROCESSING_REPORTS
from spotcheck.preprocessing.augment import STEPS, augment
from spotcheck.preprocessing.preprocess import load_rgb, to_array


def draw(rows, titles, name):
    """Draw a table of images. `rows` is a list of (label, images)."""
    fig, axes = plt.subplots(len(rows), len(titles), squeeze=False,
                             figsize=(1.6 * len(titles), 1.65 * len(rows)))
    for line, (label, images) in zip(axes, rows):
        for ax, image in zip(line, images):
            ax.imshow(image)
            ax.set(xticks=[], yticks=[])
        line[0].set_ylabel(label)
    for ax, title in zip(axes[0], titles):
        ax.set_title(title, fontsize=9)
    fig.tight_layout(pad=0.3)
    out = PREPROCESSING_REPORTS / name
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    print("Saved", out)


def main(seed=0):
    rng = np.random.default_rng(seed)
    df = pd.read_csv(FINAL, dtype={"time": str})
    train = df[(df["split"] == "train") & (df["status"] == "ok")]
    sample = train.groupby("label").sample(4, random_state=seed)
    images = [("busy" if r.label == 1 else "free", to_array(load_rgb(r.path)))
              for r in sample.itertuples()]

    alone = [(word, [x] + [step(x, rng) for step, _ in STEPS]) for word, x in images]
    draw(alone, ["original"] + [step.__name__ for step, _ in STEPS], "augment_steps.png")

    grid = [(word, [x] + [augment(x, rng) for _ in range(8)]) for word, x in images]
    draw(grid, ["original"] + [f"random {i}" for i in range(1, 9)], "augment_grid.png")


if __name__ == "__main__":
    main()