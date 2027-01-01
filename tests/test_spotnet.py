import math

import torch
from torch import nn

from spotcheck.models.spotnet import ResidualBlock, SpotNet

loss_function = nn.BCEWithLogitsLoss()


def batch(n=4):
    torch.manual_seed(0)
    return torch.randn(n, 3, 128, 128), torch.tensor([0.0, 1.0] * (n // 2))


def test_one_logit_per_image_even_for_a_single_image():
    model, (x, _) = SpotNet().eval(), batch()
    assert model(x).shape == (4,) and model(x[:1]).shape == (1,)


def test_first_loss_is_log_2():
    x, y = batch()
    assert math.isclose(loss_function(SpotNet()(x), y).item(), math.log(2), abs_tol=1e-6)


def test_block_shapes_and_shortcut():
    x = torch.randn(2, 8, 16, 16)
    assert ResidualBlock(8, 8)(x).shape == (2, 8, 16, 16)
    assert ResidualBlock(8, 12, stride=2)(x).shape == (2, 12, 8, 8)
    block = ResidualBlock(8, 8)
    nn.init.zeros_(block.main[-1].weight)            # switch the convolutions off
    assert torch.allclose(block(x), torch.relu(x))   # only the shortcut is left


def test_every_layer_learns_after_the_first_step():
    model, (x, y) = SpotNet(), batch()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    for _ in range(2):                               # step 1 moves only the last layer
        optimizer.zero_grad()
        loss_function(model(x), y).backward()
        optimizer.step()
    assert all(p.grad.abs().sum() > 0 for p in model.parameters())


def test_dropout_works_only_in_training():
    model, (x, _) = SpotNet(dropout=0.5), batch()
    nn.init.ones_(model.last.weight)
    model.eval()
    assert torch.equal(model(x), model(x))
    model.train()
    assert not torch.equal(model(x), model(x))