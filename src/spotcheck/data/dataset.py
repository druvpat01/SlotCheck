"""Feed images to PyTorch: read, augment (training only), normalize, batch."""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from spotcheck.paths import FINAL
from spotcheck.preprocessing.augment import augment
from spotcheck.preprocessing.preprocess import (
    load_rgb, load_stats, normalize, to_array)


def load_split(name, final_test=False):
    """Return the usable images of one split."""
    if name.startswith("test") and not final_test:
        raise ValueError("Test sets are opened once, at the very end")
    df = pd.read_csv(FINAL, dtype={"time": str})
    df = df[(df["split"] == name) & (df["status"] == "ok")]
    if df.empty:
        raise ValueError(f"No images in split: {name}")
    return df.reset_index(drop=True)


class SpotDataset(Dataset):
    """Gives one image and its label at a time."""

    def __init__(self, df, augmented=False):
        self.paths = df["path"].tolist()
        self.labels = df["label"].tolist()
        self.augmented = augmented
        self.mean, self.std = load_stats()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        x = to_array(load_rgb(self.paths[i]))
        if self.augmented:
            seed = torch.randint(2**62, (1,)).item()       # new for every image
            x = augment(x, np.random.default_rng(seed))
        x = normalize(x, self.mean, self.std)
        x = torch.from_numpy(x.transpose(2, 0, 1))         # channels first
        return x, torch.tensor(self.labels[i], dtype=torch.float32)


def make_loader(df, training, batch_size=128, workers=4, seed=0, augmented=None):
    """Group images into batches. Shuffle and augment only for training."""
    if augmented is None:
        augmented = training
    return DataLoader(
        SpotDataset(df, augmented), batch_size=batch_size, shuffle=training,
        drop_last=training, num_workers=workers, persistent_workers=workers > 0,
        generator=torch.Generator().manual_seed(seed))