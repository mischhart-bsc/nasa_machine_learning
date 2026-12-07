import torch
from torch import nn


def branch(channels, pool):
    layers, previous = [], 1
    for width in channels:
        layers += [
            nn.Conv1d(previous, width, 5, padding=2), nn.BatchNorm1d(width), nn.ReLU(),
            nn.MaxPool1d(pool, 2),
        ]
        previous = width
    return nn.Sequential(*layers, nn.AdaptiveMaxPool1d(8), nn.Flatten())


class TransitCNN(nn.Module):
    """Two-branch 1D CNN, a small version of Shallue & Vanderburg's AstroNet.

    One branch sees the whole orbit (secondary eclipses), the other zooms in on
    the dip (its shape).
    """

    def __init__(self):
        super().__init__()
        self.full = branch([16, 32, 64, 128], pool=5)
        self.local = branch([16, 32], pool=7)
        self.head = nn.Sequential(
            nn.Linear(128 * 8 + 32 * 8, 256), nn.ReLU(), nn.Dropout(0.4), nn.Linear(256, 1))

    def forward(self, full, local):
        features = torch.cat([self.full(full[:, None]), self.local(local[:, None])], dim=1)
        return self.head(features).squeeze(1)
