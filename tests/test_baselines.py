import numpy as np
import pandas as pd
import pytest

from spotcheck.data.dataset import load_split
from spotcheck.evaluation.metrics import scores, scores_by
from spotcheck.models.baselines import build_models, extract, hog_features


def test_scores_match_a_count_by_hand():
    s = scores([1, 1, 1, 1, 0, 0], [0.9, 0.8, 0.5, 0.1, 0.2, 0.7])
    assert s["busy_recall"] == 0.75 and s["free_recall"] == 0.5
    assert s["busy_called_free"] == 1 and s["free_called_busy"] == 1
    assert s["accuracy"] == pytest.approx(4 / 6)


def test_a_missing_class_gives_nan_not_a_crash():
    s = scores([0, 0], [0.1, 0.9])
    assert np.isnan(s["busy_recall"]) and np.isnan(s["pr_auc"])
    assert s["free_recall"] == 0.5


def test_slices_use_the_right_rows():
    df = pd.DataFrame({"label": [1, 0, 1, 0], "camera": [2, 3, 3, 2]})
    table = scores_by(df, [0.9, 0.9, 0.9, 0.1], "camera")
    assert table.loc[2, "accuracy"] == 1 and table.loc[3, "accuracy"] == 0.5
    assert table["images"].sum() == 4


def test_features_keep_the_image_order():
    df = load_split("train").sample(80, random_state=0)
    x = extract(df, workers=2)
    assert x.shape == (80, 1764) and x.dtype == np.float32
    assert np.array_equal(x[70], hog_features(df["path"].iloc[70]))


def test_majority_ignores_the_image():
    model = build_models()["majority"].fit(np.zeros((10, 3)), [1] * 6 + [0] * 4)
    assert np.allclose(model.predict_proba(np.random.rand(5, 3))[:, 1], 0.6)