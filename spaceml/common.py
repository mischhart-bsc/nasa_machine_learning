"""Shared paths, HTTP helpers and training utilities."""
import json
import random
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RUNS = ROOT / "runs"


def fetch(url, headers=None, retries=5, timeout=120):
    """GET a URL and return the body, retrying on rate limits and network errors."""
    request = urllib.request.Request(url, headers={"User-Agent": "dataset-client", **(headers or {})})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == retries - 1:
                raise
            time.sleep(float(error.headers.get("Retry-After") or 2 ** attempt))
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)


def save(path, content):
    """Write atomically, so an interrupted download never leaves a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    partial.write_bytes(content)
    partial.replace(path)


def seed_everything(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def write_metrics(name, metrics):
    path = RUNS / name / "metrics.json"
    save(path, json.dumps(metrics, indent=2).encode())
    print(json.dumps(metrics, indent=2))
    print(f"Saved to {path}")
