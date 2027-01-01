"""SpotNet: our own small ResNet. It turns one image into one number, the logit."""
import time

import torch
from torch import nn

from spotcheck.data.dataset import load_split, make_loader

WIDTHS = (32, 64, 128, 256)


class ResidualBlock(nn.Module):
    """Two convolutions, plus a shortcut that carries the input past them."""

    def __init__(self, channels_in, channels_out, stride=1):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(channels_in, channels_out, 3, stride, padding=1, bias=False),     # 3 is the kernel/filter size 
            nn.BatchNorm2d(channels_out),
            nn.ReLU(),
            nn.Conv2d(channels_out, channels_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels_out))
        
        self.shortcut = nn.Identity()       # returns its input unchanged.

        # 1 × 1 convolution is used to match the shape of the main path.
        # This is called a projection shortcut.
        if stride != 1 or channels_in != channels_out:        # make the shapes match
            self.shortcut = nn.Sequential(
                nn.Conv2d(channels_in, channels_out, 1, stride, bias=False),
                nn.BatchNorm2d(channels_out))

    def forward(self, x):
        return torch.relu(self.main(x) + self.shortcut(x))


class SpotNet(nn.Module):
    """Images (batch, 3, 128, 128) in, logits (batch,) out. Above 0 means busy."""

    def __init__(self, dropout=0.3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, WIDTHS[0], 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(WIDTHS[0]),
            nn.ReLU())
        stages, channels = [], WIDTHS[0]
        for i, width in enumerate(WIDTHS):
            stages.append(nn.Sequential(
                ResidualBlock(channels, width, stride=1 if i == 0 else 2),
                ResidualBlock(width, width)))
            channels = width
        self.stages = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool2d(1)     # reduces the output size from 256x8x8 to 256x1x1
        self.dropout = nn.Dropout(dropout)
        self.last = nn.Linear(channels, 1)
        nn.init.zeros_(self.last.weight)
        nn.init.zeros_(self.last.bias)

    def forward(self, x):
        x = self.stages(self.stem(x))
        x = self.pool(x).flatten(1)                           #preserve the batch dimension. (batch, 256)
        return self.last(self.dropout(x)).squeeze(1)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_shapes(model, x):
    """Follow a batch through the network, one part at a time."""
    print(f"{'input':<10}{str(tuple(x.shape)):<22}")
    parts = [("stem", model.stem)]
    parts += [(f"stage {i}", stage) for i, stage in enumerate(model.stages, 1)]
    for name, part in parts + [("pool", model.pool)]:
        x = part(x)
        print(f"{name:<10}{str(tuple(x.shape)):<22}{count_parameters(part):>10,} parameters")
    print(f"{'last':<10}{str((len(x),)):<22}{count_parameters(model.last):>10,} parameters")
    print(f"total: {count_parameters(model):,} parameters")


# decorator tells PyTorch that this function is performing inference rather than training.
@torch.inference_mode()     # Disables gradient tracking and related overhead
def measure_speed(model, runs=200):
    """Milliseconds for one image: the middle run and the slow end (p95)."""
    model.eval()
    x, times = torch.randn(1, 3, 128, 128), []
    for i in range(runs + 20):
        start = time.perf_counter()
        model(x)
        if i >= 20:                                           # skip the warm-up runs
            times.append(1000 * (time.perf_counter() - start))
    times = torch.tensor(times)
    return times.median().item(), times.quantile(0.95).item()


def main():
    torch.manual_seed(0)
    model = SpotNet()
    x, y = next(iter(make_loader(load_split("train"), training=True, workers=0)))
    with torch.inference_mode():
        print_shapes(model.eval(), x)
        loss = nn.functional.binary_cross_entropy_with_logits(model.train()(x), y)
    print(f"\nfirst loss on a real batch: {loss:.4f} (expected 0.6931)")
    middle, slow = measure_speed(model)
    print(f"speed on CPU, one image: {middle:.1f} ms, p95 {slow:.1f} ms (limit 50 ms)")


if __name__ == "__main__":
    main()