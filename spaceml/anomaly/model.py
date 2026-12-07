from torch import nn


class Forecaster(nn.Module):
    """LSTM that predicts the next telemetry values from the recent past."""

    def __init__(self, features, hidden=80, horizon=10):
        super().__init__()
        self.lstm = nn.LSTM(features, hidden, num_layers=2, batch_first=True, dropout=0.3)
        self.head = nn.Linear(hidden, horizon)

    def forward(self, x):
        output, _ = self.lstm(x)
        return self.head(output[:, -1])
