import pandas as pd

from spotcheck.paths import SPLIT

df = pd.read_csv(SPLIT, dtype={"time": str})
used = df[~df["split"].str.startswith("unused")]
train = used[used["split"] == "train"]
rest = used[used["split"] != "train"]


def test_no_day_in_both_train_and_evaluation():
    assert set(train["day"]).isdisjoint(rest["day"])


def test_hidden_cameras_only_in_their_own_test():
    others = used[used["split"] != "test_new_camera"]
    assert not others["camera"].isin([1, 7]).any()
    assert set(used[used["split"] == "test_new_camera"]["camera"]) == {1, 7}


def test_every_image_appears_once():
    assert df["file"].is_unique


def test_every_split_has_both_labels():
    assert (used.groupby("split")["label"].nunique() == 2).all()
