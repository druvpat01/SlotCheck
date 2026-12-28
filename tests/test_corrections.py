import pandas as pd
import pytest

from spotcheck.data.quality import apply_corrections
from spotcheck.paths import CORRECTIONS, FINAL

FIX = pd.DataFrame({"file": ["a.jpg"], "old": [1], "new": [0]})


def test_only_the_named_image_changes():
    df = pd.DataFrame({"file": ["a.jpg", "b.jpg"], "label": [1, 1]})
    assert apply_corrections(df, FIX)["label"].tolist() == [0, 1]


def test_unexpected_old_label_is_refused():
    df = pd.DataFrame({"file": ["a.jpg"], "label": [0]})
    with pytest.raises(ValueError):
        apply_corrections(df, FIX)


def test_unknown_file_is_refused():
    df = pd.DataFrame({"file": ["b.jpg"], "label": [1]})
    with pytest.raises(ValueError):
        apply_corrections(df, FIX)


def test_corrections_are_in_the_final_table():
    fixes = pd.read_csv(CORRECTIONS)
    final = pd.read_csv(FINAL, dtype={"time": str}).set_index("file")
    assert (final.loc[fixes["file"], "label"].to_numpy() == fixes["new"].to_numpy()).all()
