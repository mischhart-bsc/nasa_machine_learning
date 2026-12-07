"""Train and evaluate the transit classifier."""
import argparse

import numpy as np
import torch
from sklearn.metrics import (average_precision_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

from spaceml.common import DATA, RUNS, device, seed_everything, write_metrics
from spaceml.exoplanet.model import TransitCNN


def load():
    files = sorted((DATA / "exoplanet" / "views").glob("*.npz"))
    if not files:
        raise SystemExit("No data. Run: python -m spaceml.exoplanet.download")
    rows = [np.load(f) for f in files]
    return {key: np.stack([r[key] for r in rows])
            for key in ("full", "local", "label", "kepid", "eclipse_flag")}


def split_by_star(kepid, seed):
    """70/15/15 split; KOIs of one star never end up on both sides."""
    index = np.arange(len(kepid))
    train, rest = next(GroupShuffleSplit(1, train_size=0.7, random_state=seed)
                       .split(index, groups=kepid))
    val, test = next(GroupShuffleSplit(1, train_size=0.5, random_state=seed)
                     .split(rest, groups=kepid[rest]))
    return train, rest[val], rest[test]


@torch.no_grad()
def predict(model, data, index, dev):
    model.eval()
    out = [torch.sigmoid(model(torch.from_numpy(data["full"][i]).to(dev),
                               torch.from_numpy(data["local"][i]).to(dev))).cpu().numpy()
           for i in np.array_split(index, max(1, len(index) // 128))]
    return np.concatenate(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    seed_everything(args.seed)
    dev = device()

    data = load()
    train, val, test = split_by_star(data["kepid"], args.seed)
    labels = data["label"].astype(np.float32)
    loader = DataLoader(
        TensorDataset(*(torch.from_numpy(a[train]) for a in (data["full"], data["local"], labels))),
        batch_size=args.batch_size, shuffle=True, drop_last=len(train) > args.batch_size)

    model = TransitCNN().to(dev)
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    positives = labels[train].sum()
    loss_fn = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor((len(train) - positives) / max(positives, 1), device=dev))

    checkpoint = RUNS / "exoplanet" / "model.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    best = -1.0
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for full, local, target in loader:
            full, local, target = full.to(dev), local.to(dev), target.to(dev)
            # A transit is roughly symmetric in time, so mirroring is a free augmentation.
            flip = torch.rand(len(target), device=dev) < 0.5
            full = torch.where(flip[:, None], full.flip(1), full)
            local = torch.where(flip[:, None], local.flip(1), local)
            optimiser.zero_grad()
            loss = loss_fn(model(full, local), target)
            loss.backward()
            optimiser.step()
            total += loss.item()
        score = average_precision_score(labels[val], predict(model, data, val, dev))
        print(f"epoch {epoch + 1}: loss {total / len(loader):.3f}  val AP {score:.3f}")
        if score > best:
            best = score
            torch.save(model.state_dict(), checkpoint)

    model.load_state_dict(torch.load(checkpoint, weights_only=True))
    probability = predict(model, data, test, dev)
    truth, predicted = data["label"][test], (probability > 0.5).astype(int)
    eclipses = (data["eclipse_flag"][test] == 1) & (truth == 0)
    write_metrics("exoplanet", {
        "test_examples": int(len(test)),
        "planet_fraction": float(truth.mean()),
        "accuracy": float((predicted == truth).mean()),
        "precision": float(precision_score(truth, predicted, zero_division=0)),
        "recall": float(recall_score(truth, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(truth, probability)),
        "average_precision": float(average_precision_score(truth, probability)),
        "stellar_eclipse_false_positives": int(eclipses.sum()),
        "stellar_eclipses_rejected":
            float((predicted[eclipses] == 0).mean()) if eclipses.any() else None,
    })


if __name__ == "__main__":
    main()
