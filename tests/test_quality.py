import pandas as pd

from spotcheck.data.quality import MIN_BRIGHTNESS
from spotcheck.paths import FINAL, SPLIT

df = pd.read_csv(FINAL, dtype={"time": str})
ok = df[df["status"] == "ok"]


def test_no_rows_were_lost():
    before = pd.read_csv(SPLIT)
    assert len(df) == len(before)


def test_ok_images_are_usable():
    assert ok["brightness"].min() >= MIN_BRIGHTNESS
    assert ok[["width", "height"]].min().min() >= 32


def test_same_file_never_has_two_labels():
    assert (ok.groupby("sha256")["label"].nunique() == 1).all()
