import math

import numpy as np
import torch
from torch import nn

from spotcheck.models.pretrained import IMAGENET_MEAN, IMAGENET_STD, PretrainedNet
from spotcheck.preprocessing.preprocess import load_stats, normalize

# pretrained=False: random weights, so the tests never need the internet.
loss_function = nn.BCEWithLogitsLoss()


def batch(n=4):
    torch.manual_seed(0)
    return torch.randn(n, 3, 128, 128), torch.tensor([0.0, 1.0] * (n // 2))


def test_same_output_shape_and_first_loss_as_spotnet():
    model, (x, y) = PretrainedNet(pretrained=False), batch()
    assert math.isclose(loss_function(model(x), y).item(), math.log(2), abs_tol=1e-6)
    model.eval()
    assert model(x).shape == (4,) and model(x[:1]).shape == (1,)
    assert model.features(x).shape == (4, 512)


def test_resnet_receives_imagenet_normalization():
    model = PretrainedNet(pretrained=False)
    model.body = nn.Identity()                       # show what the ResNet would get
    image = np.random.default_rng(0).random((128, 128, 3), dtype=np.float32)
    ours = torch.from_numpy(normalize(image, *load_stats()).transpose(2, 0, 1))[None]
    wanted = normalize(image, IMAGENET_MEAN, IMAGENET_STD).transpose(2, 0, 1)
    assert np.allclose(model.features(ours)[0].numpy(), wanted, atol=1e-5)


def test_every_layer_learns_after_the_first_step():
    model, (x, y) = PretrainedNet(pretrained=False), batch()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    for _ in range(2):                               # step 1 moves only the last layer
        optimizer.zero_grad()
        loss_function(model(x), y).backward()
        optimizer.step()
    assert all(p.grad.abs().sum() > 0 for p in model.parameters())