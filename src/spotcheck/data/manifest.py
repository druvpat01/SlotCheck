import re
from pathlib import Path

import pandas as pd

from spotcheck.paths import MANIFEST as OUT
from spotcheck.paths import RAW_CNR_EXT as ROOT

PATTERN = re.compile(r"([SOR])_(\d{4}-\d{2}-\d{2})_(\d{2}.\d{2})_C0(\d)_(\d+)\.jpg")    # W date time cam_id slot_id 
WEATHER = {"S" : "sunny", "O": "overcast", "R": "rainy"}


def read_images():
    """Part A: one row per image, using only the file name."""
    rows = []
    for path in sorted(ROOT.rglob("*.jpg")):
        match = PATTERN.fullmatch(path.name)
        if match is None:
            print("Skipped, strange name:", path)
            continue
        w, day, time, camera, slot = match.groups()
        rows.append({"file": path.name, "path": path.as_posix(),
                     "weather": WEATHER[w], "day": day, "time": time,
                     "camera": int(camera), "slot": int(slot)})
    return pd.DataFrame(rows)


def read_labels():
    """Part B: one row per label, from every .txt file in LABELS."""
    rows = []
    for txt in sorted(ROOT.rglob("LABELS/*.txt")):
        for line in txt.read_text().splitlines():
            if line.strip():
                image_path, label = line.rsplit(maxsplit=1)
                rows.append({"file": Path(image_path).name, "label": int(label)})
    labels = pd.DataFrame(rows).drop_duplicates()
    conflicts = labels[labels["file"].duplicated(keep=False)]
    if len(conflicts):
        raise ValueError(f"Same image, two different labels:\n{conflicts}")
    return labels


def main():

    images, labels = read_images(), read_labels()

    # Part C: join the two tables using the file name 
    both = images.merge(labels, on="file", how="outer", indicator=True)
    print("Images with no labels: ", (both["_merge"] == "left_only").sum())
    print("Labels with no images: ", (both["_merge"] == "right_only").sum())

    df = images.merge(labels,on="file", validate="one_to_one")
    df["source"] = "cnr_ext"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Rows saved: {len(df)}")

    # Part D: count free and busy 
    names = df["label"].map({0: "free", 1: "busy"})
    print(pd.crosstab([df['camera'], df['weather']],names))
    print(pd.crosstab([df['day'], df['weather']],names))

if __name__ == "__main__":
    main()
