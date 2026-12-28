import pandas as pd

from spotcheck.paths import FINAL, SPLIT


def load_with_original_labels():
    """The final table, but with the dataset's own labels, before our corrections.

    An audit measures the dataset's mistakes. With corrected labels it would
    wrongly report that there were none.
    """
    final = pd.read_csv(FINAL, dtype={"time": str}).drop(columns="label")
    original = pd.read_csv(SPLIT, usecols=["file", "label"])
    return final.merge(original, on="file", validate="one_to_one")
