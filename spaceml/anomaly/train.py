"""Train one LSTM per telemetry channel on normal data, then score the test data."""
import argparse
import ast
import copy

import numpy as np
import pandas as pd
import torch

from spaceml.anomaly.detect import count_matches, detect
from spaceml.anomaly.model import Forecaster
from spaceml.common import DATA, RUNS, device, save, seed_everything, write_metrics

HORIZON = 10


def read_channel(split, channel):
    frame = pd.read_parquet(DATA / "anomaly" / split / f"{channel}.parquet")
    return frame.drop(columns="timestep").to_numpy(dtype=np.float32, copy=True)


def batches(series, starts, window, size):
    """Yield (inputs, targets): `window` steps in, the next HORIZON values out."""
    inputs = torch.arange(window, device=series.device)
    targets = torch.arange(window, window + HORIZON, device=series.device)
    for part in starts.to(series.device).split(size):
        yield series[part[:, None] + inputs], series[part[:, None] + targets, 0]


def fit(train, args, dev):
    series = torch.from_numpy(train).to(dev)
    starts = torch.arange(0, len(train) - args.window - HORIZON, args.stride)
    held = max(1, len(starts) // 5)
    # Hold out the end of the series; skip windows that would overlap it.
    gap = (args.window + HORIZON) // args.stride
    fit_starts, val_starts = starts[: max(1, len(starts) - held - gap)], starts[-held:]

    model = Forecaster(train.shape[1], horizon=HORIZON).to(dev)
    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr)
    best, best_state, stale = np.inf, None, 0
    for _ in range(args.epochs):
        model.train()
        for x, y in batches(series, fit_starts[torch.randperm(len(fit_starts))], args.window, 64):
            optimiser.zero_grad()
            torch.nn.functional.mse_loss(model(x), y).backward()
            optimiser.step()
        model.eval()
        with torch.no_grad():
            loss = np.mean([torch.nn.functional.mse_loss(model(x), y).item()
                            for x, y in batches(series, val_starts, args.window, 256)])
        if loss < best - 1e-5:
            best, best_state, stale = loss, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= args.patience:
                break
    if best_state:
        model.load_state_dict(best_state)
    return model


@torch.no_grad()
def errors_of(model, test, window, dev):
    """Absolute one-step-ahead error for test[window:].

    The first `window` steps have no history: the training series does not
    necessarily end where the test series begins, so it is not used as one.
    """
    model.eval()
    series = torch.from_numpy(test).to(dev)
    starts = torch.arange(len(test) - window, device=dev)
    inputs = torch.arange(window, device=dev)
    predicted = torch.cat([model(series[part[:, None] + inputs])[:, 0]
                           for part in starts.split(512)])
    return np.abs(predicted.cpu().numpy() - test[window:, 0])


def summarise(counts):
    tp, fp, fn = (int(v) for v in counts)
    precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"true_positives": tp, "false_positives": fp, "missed": fn,
            "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / max(precision + recall, 1e-12)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channels", nargs="*", help="e.g. P-1 T-1 (default: all)")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--window", type=int, default=100)
    parser.add_argument("--stride", type=int, default=2, help="step between training windows")
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    seed_everything(args.seed)
    dev = device()

    labels_path = DATA / "anomaly" / "labeled_anomalies.csv"
    if not labels_path.exists():
        raise SystemExit("No data. Run: python -m spaceml.anomaly.download")
    labels = pd.read_csv(labels_path)
    channels = args.channels or sorted(labels["chan_id"].unique())
    unknown = set(channels) - set(labels["chan_id"])
    if unknown:
        raise SystemExit(f"Unknown channels: {sorted(unknown)}")

    rows = []
    for number, channel in enumerate(channels, 1):
        # P-2 has two label rows, so merge all rows of a channel.
        own = labels[labels["chan_id"] == channel]
        truth = [tuple(s) for text in own["anomaly_sequences"] for s in ast.literal_eval(text)]
        train, test = read_channel("train", channel), read_channel("test", channel)
        model = fit(train, args, dev)
        path = RUNS / "anomaly" / "models" / f"{channel}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), path)

        found = [(a + args.window, b + args.window)
                 for a, b in detect(errors_of(model, test, args.window, dev))]
        tp, fp, fn = count_matches(truth, found)
        rows.append({"channel": channel, "spacecraft": own["spacecraft"].iloc[0],
                     "tp": tp, "fp": fp, "fn": fn, "detected": str(found)})
        print(f"[{number}/{len(channels)}] {channel}: "
              f"{tp} caught, {fn} missed, {fp} false alarms", flush=True)

    result = pd.DataFrame(rows)
    save(RUNS / "anomaly" / "channels.csv", result.to_csv(index=False).encode())
    metrics = {"channels": len(result), "overall": summarise(result[["tp", "fp", "fn"]].sum())}
    for craft, group in result.groupby("spacecraft"):
        metrics[craft] = summarise(group[["tp", "fp", "fn"]].sum())
    write_metrics("anomaly", metrics)


if __name__ == "__main__":
    main()
