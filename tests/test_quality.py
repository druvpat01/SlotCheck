import pandas as pd

df = pd.read_csv("data/manifests/cnr_ext_final.csv", dtype={"time": str})
ok = df[df["status"] == "ok"]


def test_no_rows_were_lost():
    before = pd.read_csv("data/manifests/cnr_ext_split.csv")
    assert len(df) == len(before)


def test_ok_images_are_usable():
    assert ok["brightness"].min() >= 10.0
    assert ok[["width", "height"]].min().min() >= 32


def test_same_file_never_has_two_labels():
    assert (ok.groupby("sha256")["label"].nunique() == 1).all()