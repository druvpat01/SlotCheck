"""Check the batches that the model will really receive."""
import time

import matplotlib.pyplot as plt

from spotcheck.data.dataset import load_split, make_loader
from spotcheck.paths import PREPROCESSING_REPORTS
from spotcheck.preprocessing.preprocess import load_stats


def save_batch(x, y, out=PREPROCESSING_REPORTS / "batch.png", n=32):
    """Undo the normalization and draw the first images with their labels."""
    mean, std = load_stats()
    images = (x[:n].permute(0, 2, 3, 1).numpy() * std + mean).clip(0, 1)
    fig, axes = plt.subplots(4, n // 4, figsize=(12, 6.6))
    for ax, image, label in zip(axes.ravel(), images, y):
        ax.imshow(image)
        ax.set_title("busy" if label == 1 else "free", fontsize=8)
        ax.axis("off")
    fig.tight_layout(pad=0.4)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    print("Saved", out)


def main(batches=40):
    for name in ["train", "val"]:
        df = load_split(name)
        loader = make_loader(df, training=name == "train")
        print(f"\n{name}: {len(df)} images, {len(loader)} batches, "
              f"{df['label'].mean():.1%} busy")
        # the loader provies batches (batch of images, batch of labels), we are iterating over batches 
        for i, (x, y) in enumerate(loader):
            if i == 0:
                print("  x:", tuple(x.shape), x.dtype, " y:", tuple(y.shape), y.dtype)
                print(f"  first batch: mean {x.mean():.2f}, std {x.std():.2f}, "
                      f"{y.mean():.1%} busy")
                if name == "train":
                    save_batch(x, y)
                start = time.perf_counter()
            if i == batches:
                break
        speed = batches * len(x) / (time.perf_counter() - start)
        print(f"  speed: {speed:.0f} images per second")


if __name__ == "__main__":
    main()