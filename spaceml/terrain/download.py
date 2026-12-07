"""Fetch a subset of AI4Mars (Curiosity NavCam) without downloading the 16 GB zip.

Zenodo supports HTTP range requests, so only the zip index and the selected files
are transferred. Images and labels are resized before saving.
"""
import argparse
import io
import random
import struct
import time
import zipfile
import zlib

from PIL import Image
from tqdm import tqdm

from spaceml.common import DATA, fetch, save

URL = "https://zenodo.org/api/records/15995036/files/ai4mars-dataset-merged-0.6.zip/content"
SIZE = 16_232_481_989
BASE = "ai4mars-dataset-merged-0.6/msl/ncam/"
IMAGES = BASE + "images/edr/"
TRAIN = BASE + "labels/train/"
TEST = BASE + "labels/test/masked-gold-min3-100agree/"
OUT = DATA / "terrain"


class RemoteFile(io.RawIOBase):
    """Just enough of a seekable file for zipfile to read the index."""

    def __init__(self):
        self.position = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset + {0: 0, 1: self.position, 2: SIZE}[whence]
        return self.position

    def read(self, length=-1):
        end = SIZE if length < 0 else min(SIZE, self.position + length)
        if end <= self.position:
            return b""
        content = get_range(self.position, end)
        self.position += len(content)
        return content


def get_range(start, end):
    # Zenodo limits request rates; stay under about 2 requests per second.
    time.sleep(0.5)
    content = fetch(URL, {"Range": f"bytes={start}-{end - 1}"}, retries=8, timeout=300)
    if len(content) != end - start:
        raise IOError(f"expected {end - start} bytes, got {len(content)}")
    return content


def extract(blob, offset, info):
    """Decompress one member from a blob that starts at zip offset `offset`."""
    at = info.header_offset - offset
    name_length, extra_length = struct.unpack("<HH", blob[at + 26:at + 30])
    start = at + 30 + name_length + extra_length
    raw = blob[start:start + info.compress_size]
    content = raw if info.compress_type == zipfile.ZIP_STORED else zlib.decompress(raw, -15)
    if zlib.crc32(content) != info.CRC:
        raise IOError(f"checksum mismatch: {info.filename}")
    return content


def member_end(info):
    # 30-byte local header + name + extra field (padded generously) + data
    return min(SIZE, info.header_offset + 30 + len(info.filename.encode()) + 1024
               + info.compress_size)


def group(items, gap=256 * 1024, limit=8 * 1024 * 1024):
    """Merge neighbouring members so that fewer requests are needed."""
    groups = []
    for item in sorted(items, key=lambda i: i[0].header_offset):
        info = item[0]
        if groups:
            start = groups[-1][0][0].header_offset
            previous_end = member_end(groups[-1][-1][0])
            if info.header_offset - previous_end < gap and member_end(info) - start < limit:
                groups[-1].append(item)
                continue
        groups.append([item])
    return groups


def stem(label_path):
    return label_path.rsplit("/", 1)[-1].removesuffix(".png").removesuffix("_merged")


def select(members, train_count, test_count, seed):
    """Return (zip member, destination, is_label) for the chosen pairs."""
    images = {n.rsplit("/", 1)[-1].rsplit(".", 1)[0]: n for n in members if n.startswith(IMAGES)}
    rng = random.Random(seed)
    chosen, used = [], set()
    for split, prefix, count in (("test", TEST, test_count), ("train", TRAIN, train_count)):
        labels = sorted(n for n in members
                        if n.startswith(prefix) and n.endswith(".png")
                        and stem(n) in images and stem(n) not in used)
        rng.shuffle(labels)
        for label in labels[: count or None]:
            name = stem(label)
            used.add(name)
            chosen.append((members[images[name]], OUT / split / "images" / f"{name}.jpg", False))
            chosen.append((members[label], OUT / split / "labels" / f"{name}.png", True))
    return chosen


def store(content, destination, is_label, size):
    image = Image.open(io.BytesIO(content)).convert("L")
    # Nearest neighbour keeps label values as class ids.
    image = image.resize((size, size), Image.NEAREST if is_label else Image.BILINEAR)
    buffer = io.BytesIO()
    image.save(buffer, "PNG" if is_label else "JPEG", **({} if is_label else {"quality": 92}))
    save(destination, buffer.getvalue())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=int, default=800, help="training images (0 = all)")
    parser.add_argument("--test", type=int, default=0, help="expert test images (0 = all)")
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    print("Reading the zip index (about 27 MB)...")
    members = {i.filename: i for i in zipfile.ZipFile(RemoteFile()).infolist()}
    wanted = [w for w in select(members, args.train, args.test, args.seed) if not w[1].exists()]
    total = sum(w[0].compress_size for w in wanted)
    print(f"{len(wanted)} files, about {total / 1e6:.0f} MB")

    for items in tqdm(group(wanted), desc="requests"):
        start = items[0][0].header_offset
        blob = get_range(start, max(member_end(i[0]) for i in items))
        for info, destination, is_label in items:
            store(extract(blob, start, info), destination, is_label, args.size)
    for split in ("train", "test"):
        print(f"{split}: {len(list((OUT / split / 'labels').glob('*.png')))} pairs")


if __name__ == "__main__":
    main()
