"""Scores for any model. Every model in this project is judged by this file."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


def scores(labels, probs, threshold=0.5):
    """Compare the true labels with the predicted chance of busy."""
    labels, probs = np.asarray(labels), np.asarray(probs)
    said_busy = probs >= threshold
    busy, free = labels == 1, labels == 0
    return {
        "images": len(labels),
        "accuracy": (said_busy == busy).mean(),
        "busy_recall": said_busy[busy].mean() if busy.any() else np.nan,
        "free_recall": (~said_busy[free]).mean() if free.any() else np.nan,
        "busy_called_free": int((busy & ~said_busy).sum()),
        "free_called_busy": int((free & said_busy).sum()),
        "pr_auc": (average_precision_score(labels, probs)
                   if busy.any() and free.any() else np.nan),
    }


def scores_by(df, probs, column, threshold=0.5):
    """The same scores for each camera, weather or hour."""
    probs = np.asarray(probs)
    keys = df[column].to_numpy()
    rows = {key: scores(df["label"].to_numpy()[keys == key], probs[keys == key], threshold)
            for key in np.unique(keys)}
    table = pd.DataFrame.from_dict(rows, orient="index")
    return table.rename_axis(column)