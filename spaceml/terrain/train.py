"""Train the terrain segmentation model and score it on the expert-labelled test set."""
import argparse

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from spaceml.common import DATA, RUNS, device, seed_everything, write_metrics
from spaceml.terrain.model import UNet

CLASSES = ["soil", "bedrock", "sand", "big_rock"]
COLOURS = np.array([[194, 140, 82], [128, 128, 128], [240, 214, 90], [200, 50, 50]], dtype=np.uint8)
NULL = 255


class Terrain(Dataset):
    def __init__(self, files, augment=False):
        self.files, self.augment = files, augment

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        path = self.files[i]
        image = np.asarray(Image.open(path.parents[1] / "images" / f"{path.stem}.jpg"),
                           dtype=np.float32) / 255
        label = np.array(Image.open(path), dtype=np.int64)
        label[label >= len(CLASSES)] = NULL
        if self.augment:
            if np.random.rand() < 0.5:
                image, label = image[:, ::-1], label[:, ::-1]
            image = np.clip(image * np.random.uniform(0.8, 1.2), 0, 1)
        image = ((image - image.mean()) / (image.std() + 1e-6)).astype(np.float32)
        return torch.from_numpy(image.copy())[None], torch.from_numpy(label.copy())


def files(split):
    found = sorted((DATA / "terrain" / split / "labels").glob("*.png"))
    if not found:
        raise SystemExit("No data. Run: python -m spaceml.terrain.download")
    return found


def class_weights(paths):
    counts = np.zeros(len(CLASSES))
    for path in paths:
        counts += np.bincount(np.asarray(Image.open(path)).ravel(), minlength=256)[: len(CLASSES)]
    weights = 1 / np.sqrt(counts / counts.sum() + 1e-6)
    weights[counts == 0] = 0
    return torch.tensor(weights / weights[counts > 0].mean(), dtype=torch.float32)


@torch.no_grad()
def confusion(model, loader, dev):
    """Rows are truth, columns prediction, over labelled pixels only."""
    model.eval()
    n = len(CLASSES)
    matrix = np.zeros((n, n), dtype=np.int64)
    for image, label in loader:
        predicted = model(image.to(dev)).argmax(1).cpu()
        keep = label != NULL
        matrix += np.bincount((label[keep] * n + predicted[keep]).numpy(),
                              minlength=n * n).reshape(n, n)
    return matrix


def scores(matrix):
    hit = np.diag(matrix)
    union = matrix.sum(0) + matrix.sum(1) - hit
    iou = {c: float(hit[i] / union[i]) if matrix[i].sum() else None
           for i, c in enumerate(CLASSES)}
    present = [v for v in iou.values() if v is not None]
    return {"pixel_accuracy": float(hit.sum() / max(matrix.sum(), 1)),
            "mean_iou": float(np.mean(present)), "iou": iou}


@torch.no_grad()
def preview(model, dataset, dev, count=6):
    """Save rows of image | expert label | prediction (unlabelled pixels black)."""
    model.eval()
    rows = []
    for i in range(min(count, len(dataset))):
        image, label = dataset[i]
        predicted = model(image[None].to(dev)).argmax(1)[0].cpu().numpy()
        grey = image[0].numpy()
        grey = ((grey - grey.min()) / (np.ptp(grey) + 1e-6) * 255).astype(np.uint8)
        label = label.numpy()
        truth = np.where((label != NULL)[..., None], COLOURS[np.minimum(label, 3)], 0)
        rows.append(np.concatenate(
            [np.stack([grey] * 3, -1), truth.astype(np.uint8), COLOURS[predicted]], axis=1))
    path = RUNS / "terrain" / "preview.png"
    Image.fromarray(np.concatenate(rows)).save(path)
    print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    seed_everything(args.seed)
    dev = device()

    paths = files("train")
    order = np.random.default_rng(args.seed).permutation(len(paths))
    held = max(1, len(paths) // 10)
    val_paths, train_paths = [paths[i] for i in order[:held]], [paths[i] for i in order[held:]]
    train = DataLoader(Terrain(train_paths, augment=True), batch_size=args.batch_size,
                       shuffle=True, drop_last=len(train_paths) > args.batch_size)
    val = DataLoader(Terrain(val_paths), batch_size=args.batch_size)
    test_set = Terrain(files("test"))

    model = UNet().to(dev)
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, args.epochs)
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights(train_paths).to(dev),
                                        ignore_index=NULL)

    checkpoint = RUNS / "terrain" / "model.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    best = -1.0
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for image, label in tqdm(train, desc=f"epoch {epoch + 1}", leave=False):
            if not (label != NULL).any():
                continue
            optimiser.zero_grad()
            loss = loss_fn(model(image.to(dev)), label.to(dev))
            loss.backward()
            optimiser.step()
            total += loss.item()
        schedule.step()
        result = scores(confusion(model, val, dev))
        print(f"epoch {epoch + 1}: loss {total / len(train):.3f}  "
              f"val mIoU {result['mean_iou']:.3f}")
        if result["mean_iou"] > best:
            best = result["mean_iou"]
            torch.save(model.state_dict(), checkpoint)

    model.load_state_dict(torch.load(checkpoint, weights_only=True))
    matrix = confusion(model, DataLoader(test_set, batch_size=args.batch_size), dev)
    write_metrics("terrain", {"train_images": len(train_paths), "test_images": len(test_set),
                              **scores(matrix)})
    preview(model, test_set, dev)


if __name__ == "__main__":
    main()
