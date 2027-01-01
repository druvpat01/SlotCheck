"""ResNet-18 that already learned from ImageNet, to compare with SpotNet."""
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from spotcheck.data.dataset import load_split, make_loader
from spotcheck.evaluation.metrics import scores, scores_by
from spotcheck.models.baselines import draw_mistakes
from spotcheck.models.spotnet import SpotNet, count_parameters, measure_speed
from spotcheck.paths import PRETRAINED_REPORTS
from spotcheck.preprocessing.preprocess import load_stats


# the standard mean and standard deviation values used for ImageNet preprocessing.
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


class PretrainedNet(nn.Module):
    """Same input and output as SpotNet, so the training script can use either."""

    def __init__(self, dropout=0.3, pretrained=True):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.body = resnet18(weights=weights)
        channels = self.body.fc.in_features                   # 512
        self.body.fc = nn.Identity()                          # remove the 1,000-class layer
        self.dropout = nn.Dropout(dropout)
        self.last = nn.Linear(channels, 1)
        nn.init.zeros_(self.last.weight)
        nn.init.zeros_(self.last.bias)

        # Our normalization -> ImageNet normalization, as one scale and one shift.
        mean, std = load_stats()
        scale = std / IMAGENET_STD
        shift = (mean - IMAGENET_MEAN) / IMAGENET_STD

        # buffer is a tensor that belongs to the model but is not a trainable parameter.
        self.register_buffer("scale", torch.from_numpy(scale).view(1, 3, 1, 1))
        self.register_buffer("shift", torch.from_numpy(shift).view(1, 3, 1, 1))

    def features(self, x):
        """512 numbers per image, before the last layer."""
        return self.body(x * self.scale + self.shift)

    def forward(self, x):
        return self.last(self.dropout(self.features(x))).squeeze(1)


def compare_size_and_speed(models):
    rows = {}
    for name, model in models.items():
        middle, slow = measure_speed(model)
        rows[name] = {"parameters": f"{count_parameters(model):,}",
                      "ms": round(middle, 1), "p95_ms": round(slow, 1)}
    print(pd.DataFrame.from_dict(rows, orient="index").to_string())


@torch.inference_mode()
def extract(model, df):
    """Frozen features of many images: one row per image, in the order of df."""
    model.eval()
    loader = make_loader(df, training=False)
    return np.concatenate([model.features(x).numpy() for x, _ in loader])


def main():
    torch.manual_seed(0)
    model = PretrainedNet()
    compare_size_and_speed({"SpotNet": SpotNet(), "ResNet-18": model})

    train, val = load_split("train"), load_split("val")
    start = time.perf_counter()
    x_train, x_val = extract(model, train), extract(model, val)
    print(f"\n{x_train.shape[1]} features per image, "
          f"{time.perf_counter() - start:.0f} s for {len(train) + len(val)} images")

    # The same classifier as the HOG baseline, so only the features differ.
    classifier = make_pipeline(
        StandardScaler(), LogisticRegression(alpha=100, max_iter=1000))
    classifier.fit(x_train, train["label"])
    probs = classifier.predict_proba(x_val)[:, 1]             # column 1 = busy

    table = pd.DataFrame.from_dict({
        "train": scores(train["label"], classifier.predict_proba(x_train)[:, 1]),
        "val": scores(val["label"], probs)}, orient="index").rename_axis("split")
    
    PRETRAINED_REPORTS.mkdir(parents=True, exist_ok=True)

    table.to_csv(PRETRAINED_REPORTS / "frozen_scores.csv", float_format="%.4f")

    print("\nfrozen ResNet-18 + logistic regression\n" + table.round(4).to_string())

    val = val.assign(hour=val["time"].str[:2])

    for column in ["camera", "weather", "hour", "day"]:
        part = scores_by(val, probs, column)
        
        part.to_csv(PRETRAINED_REPORTS / f"frozen_by_{column}.csv", float_format="%.4f")
        print(f"\nfrozen features on val, by {column}\n" + part.round(3).to_string())

    draw_mistakes(val, probs, PRETRAINED_REPORTS / "frozen_mistakes.png")


if __name__ == "__main__":
    main()