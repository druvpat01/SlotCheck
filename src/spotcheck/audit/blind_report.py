import math

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from spotcheck.audit.original_labels import load_with_original_labels
from spotcheck.paths import AUDIT_REPORTS, BLIND_LABELS


def likely_range(wrong, total, z=1.96):
    """Wilson interval: the range that probably holds the true rate."""
    p = wrong / total
    middle = (p + z**2 / (2 * total)) / (1 + z**2 / total)
    half = z / (1 + z**2 / total) * math.sqrt(p * (1 - p) / total + z**2 / (4 * total**2))
    return max(0, middle - half), middle + half


def main():
    mine = pd.read_csv(BLIND_LABELS).dropna(subset=["answer"])
    final = load_with_original_labels()
    df = mine.merge(final.drop(columns="path"), on="file", validate="one_to_one")
    df["dataset"] = df["label"].map({0: "free", 1: "busy"})

    for group, part in df.groupby("group"):
        sure = part[part["answer"] != "unsure"]
        wrong = (sure["answer"] != sure["dataset"]).sum()
        low, high = likely_range(wrong, len(sure))
        print(f"\n{group}: {len(part)} images, {len(part) - len(sure)} unsure")
        print(f"disagree: {wrong} of {len(sure)} = {wrong / len(sure):.1%} "
              f"(likely between {low:.1%} and {high:.1%})")
        print(pd.crosstab(part["dataset"], part["answer"]))

    bad = df[(df["answer"] != "unsure") & (df["answer"] != df["dataset"])]
    print("\n", bad[["file", "group", "dataset", "answer", "brightness"]].to_string(index=False))

    if len(bad):
        show = bad.head(40)
        lines = math.ceil(len(show) / 8)
        fig, axes = plt.subplots(lines, 8, figsize=(16, 2.4 * lines), squeeze=False)
        for ax in axes.ravel():
            ax.axis("off")
        for ax, (_, r) in zip(axes.ravel(), show.iterrows()):
            ax.imshow(Image.open(r["path"]).convert("RGB"))
            ax.set_title(f"dataset: {r['dataset']}\nyou: {r['answer']}", fontsize=8)
        AUDIT_REPORTS.mkdir(parents=True, exist_ok=True)
        fig.savefig(AUDIT_REPORTS / "label_disagreements.png", bbox_inches="tight")


if __name__ == "__main__":
    main()
