"""Download SMAP and MSL telemetry (about 9 MB) and JPL's anomaly labels.

The original S3 archive of the telemanom project now returns 403, so the channel
files come from a pinned revision of a community mirror on Hugging Face.
"""
import argparse

import pandas as pd
from tqdm import tqdm

from spaceml.common import DATA, fetch, save

MIRROR = ("https://huggingface.co/datasets/appleparan/telemanom/resolve/"
          "2d22e1061be83a88b7b9e48df35163d5147adc9d")
LABELS = "https://raw.githubusercontent.com/khundman/telemanom/master/labeled_anomalies.csv"
OUT = DATA / "anomaly"


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    labels = OUT / "labeled_anomalies.csv"
    if not labels.exists():
        save(labels, fetch(LABELS))
    channels = sorted(pd.read_csv(labels)["chan_id"].unique())
    for channel in tqdm(channels, desc="channels"):
        for split in ("train", "test"):
            path = OUT / split / f"{channel}.parquet"
            if not path.exists():
                save(path, fetch(f"{MIRROR}/data/{split}/{channel}.parquet"))
    print(f"{len(channels)} channels in {OUT}")


if __name__ == "__main__":
    main()
