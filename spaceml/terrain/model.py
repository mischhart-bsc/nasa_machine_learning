import torch
from torch import nn


def block(inputs, outputs):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1, bias=False), nn.BatchNorm2d(outputs), nn.ReLU(),
        nn.Conv2d(outputs, outputs, 3, padding=1, bias=False), nn.BatchNorm2d(outputs), nn.ReLU())


class UNet(nn.Module):
    """Compact U-Net for greyscale NavCam images. Input size must divide by 16."""

    def __init__(self, classes=4, width=24):
        super().__init__()
        w = [width * 2 ** i for i in range(5)]
        self.down = nn.ModuleList([block(a, b) for a, b in zip([1] + w[:-1], w)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(w[i], w[i - 1], 2, 2) for i in range(4, 0, -1)])
        self.merge = nn.ModuleList([block(2 * w[i - 1], w[i - 1]) for i in range(4, 0, -1)])
        self.head = nn.Conv2d(w[0], classes, 1)

    def forward(self, x):
        skips = []
        for i, layer in enumerate(self.down):
            x = layer(x if i == 0 else nn.functional.max_pool2d(x, 2))
            skips.append(x)
        for up, merge, skip in zip(self.up, self.merge, reversed(skips[:-1])):
            x = merge(torch.cat([up(x), skip], dim=1))
        return self.head(x)
