"""Download labelled Kepler targets and save their phase-folded views.

Labels come from the NASA Exoplanet Archive KOI table, light curves from the
public Kepler bucket on AWS (the same files MAST serves). Raw FITS files are
processed in memory and not kept, so disk use stays small.
"""
import argparse
import io
import urllib.parse
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from astropy.io import fits
from tqdm import tqdm

from spaceml.common import DATA, fetch, save
from spaceml.exoplanet.preprocess import make_views

TAP = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
BUCKET = "https://stpubdata.s3.amazonaws.com"
QUERY = (
    "select kepid,kepoi_name,koi_disposition,koi_period,koi_time0bk,koi_duration,"
    "koi_fpflag_ss from cumulative where koi_disposition in ('CONFIRMED','FALSE POSITIVE')"
)
OUT = DATA / "exoplanet"


def koi_table():
    path = OUT / "koi.csv"
    if not path.exists():
        url = TAP + "?" + urllib.parse.urlencode({"query": QUERY, "format": "csv"})
        save(path, fetch(url))
    return pd.read_csv(path).dropna(subset=["koi_period", "koi_time0bk", "koi_duration"])


def light_curve_keys(kepid):
    kic = f"{kepid:09d}"
    prefix = f"kepler/public/lightcurves/{kic[:4]}/{kic}/"
    xml = fetch(f"{BUCKET}/?list-type=2&prefix={prefix}")
    keys = (e.text for e in ET.fromstring(xml).iter() if e.tag.endswith("}Key"))
    return sorted(k for k in keys if k.endswith("_llc.fits"))


def read_quarter(content):
    with fits.open(io.BytesIO(content), memmap=False) as hdus:
        table = hdus[1].data
        return (np.asarray(table["TIME"], dtype=np.float64),
                np.asarray(table["PDCSAP_FLUX"], dtype=np.float64))


def process_star(kepid, kois):
    pending = [k for k in kois.itertuples() if not (OUT / "views" / f"{k.kepoi_name}.npz").exists()]
    if not pending:
        return
    quarters = [read_quarter(fetch(f"{BUCKET}/{key}")) for key in light_curve_keys(kepid)]
    for koi in pending:
        full, local = make_views(quarters, koi.koi_period, koi.koi_time0bk, koi.koi_duration / 24)
        buffer = io.BytesIO()
        np.savez_compressed(
            buffer, full=full, local=local, kepid=kepid,
            label=int(koi.koi_disposition == "CONFIRMED"),
            eclipse_flag=int(koi.koi_fpflag_ss == 1),
        )
        save(OUT / "views" / f"{koi.kepoi_name}.npz", buffer.getvalue())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stars", type=int, default=600,
                        help="stars to download, several MB of transfer each (0 = all)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    table = koi_table()
    stars = np.random.default_rng(args.seed).permutation(table["kepid"].unique())
    if args.stars:
        stars = stars[: args.stars]

    failed = 0
    with ThreadPoolExecutor(args.workers) as pool:
        jobs = {pool.submit(process_star, int(s), table[table["kepid"] == s]): s for s in stars}
        for job in tqdm(as_completed(jobs), total=len(jobs), desc="stars"):
            if job.exception():
                failed += 1
                tqdm.write(f"KIC {jobs[job]} failed: {job.exception()}")
    print(f"{len(list((OUT / 'views').glob('*.npz')))} examples in {OUT / 'views'}, "
          f"{failed} stars failed (run again to retry)")


if __name__ == "__main__":
    main()
