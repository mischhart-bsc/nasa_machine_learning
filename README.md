# Space machine learning on real NASA data

Three self-contained projects, each with a download script, a model and an evaluation.

| Project | Task | Model | Data | Package |
|---|---|---|---|---|
| Exoplanet finder | Planet or false positive? | Two-branch 1D CNN | Kepler light curves | `spaceml/exoplanet` |
| Mars terrain segmentation | Soil, bedrock, sand or big rock, per pixel | U-Net | AI4Mars (Curiosity NavCam) | `spaceml/terrain` |
| Spacecraft anomaly detection | Flag unusual telemetry | LSTM forecaster | SMAP and MSL telemetry | `spaceml/anomaly` |

**Status:** the code is in place. No model has been trained on the real data yet, so this README reports no results. The training code has been run on small synthetic inputs only, and the exoplanet and terrain download scripts have not yet been run against the live servers.

## Setup

Needs Python (developed with 3.13 on Windows). About 1.5 GB of disk for the environment.

```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1
```

```powershell
.\.venv\Scripts\Activate.ps1
```

On Linux or macOS: `python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt`.

Everything runs on CPU, and uses a CUDA GPU automatically if PyTorch can see one. Downloads go to `data/`, models and metrics to `runs/`; both are ignored by git. All download scripts skip files that already exist, so an interrupted run can simply be restarted.

## Datasets

All are free and need no account.

| Data | Source | What the script transfers |
|---|---|---|
| KOI labels | [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/docs/Kepler_KOI_docs.html), `cumulative` table | One CSV |
| Kepler light curves | [MAST Kepler data](https://archive.stsci.edu/missions-and-data/kepler), read from the public `stpubdata` AWS bucket | Several MB per star; only small processed views are kept |
| AI4Mars 0.6 (CC BY 4.0) | [Zenodo record 15995036](https://zenodo.org/records/15995036), NASA JPL | Selected files out of the 16 GB zip, via HTTP range requests |
| SMAP / MSL telemetry (BSD-3) | [Community mirror on Hugging Face](https://huggingface.co/datasets/appleparan/telemanom) | About 9 MB |
| Anomaly labels | [telemanom](https://github.com/khundman/telemanom), `labeled_anomalies.csv` | 4 kB |

The original telemetry archive linked by many tutorials (`s3-us-west-2.amazonaws.com/telemanom/data.zip`) returns 403. The mirror used here is not run by NASA or the paper's authors; it is pinned to one revision. The telemanom README also points to a [Kaggle copy](https://www.kaggle.com/datasets/patrickfleith/nasa-anomaly-detection-dataset-smap-msl) (account needed) if you want to cross-check.

## 1. Exoplanet finder

When a planet crosses its star, the star dims slightly. The model learns to tell that dip from look-alikes such as eclipsing binaries.

```powershell
python -m spaceml.exoplanet.download --stars 600
```

```powershell
python -m spaceml.exoplanet.train
```

- **Labels:** `CONFIRMED` (planet) against `FALSE POSITIVE`. `CANDIDATE` objects are left out.
- **Preprocessing:** each quarter is detrended with a running median that skips the transit, then folded on the catalogued period into a whole-orbit view (2001 bins) and a zoomed view (201 bins).
- **Split:** 70/15/15 by star, so one star is never in both training and test.
- **Metrics:** precision, recall, ROC AUC, average precision, and the share of false positives flagged as stellar eclipses that the model rejects. Saved to `runs/exoplanet/metrics.json`.
- **Limits:** this classifies signals that the Kepler pipeline already found, using its period and timing; it does not search raw light curves for new ones. False positives include more than eclipsing binaries. Views are normalised by depth, so the model does not see how deep the dip is.
- `--stars 0` downloads every labelled star. That is tens of GB of transfer.

The approach follows [Shallue & Vanderburg (2018)](https://arxiv.org/abs/1712.05044), who used it to find Kepler-90i. The network here is much smaller.

## 2. Mars rover terrain segmentation

Knowing which ground is sand matters: NASA's Spirit rover got stuck in soft soil in 2009 and never drove again.

```powershell
python -m spaceml.terrain.download --train 800
```

```powershell
python -m spaceml.terrain.train
```

- **Data:** Curiosity NavCam images only (greyscale), resized to 256×256. Opportunity, Spirit, Perseverance and MastCam images are not used.
- **Classes:** 0 soil, 1 bedrock, 2 sand, 3 big rock. Pixels labelled 255 (unlabelled) are ignored in loss and metrics.
- **Test set:** the expert labels where all three experts agree (`masked-gold-min3-100agree`). These are the clearer pixels, so scores on them are likely higher than on ambiguous terrain.
- **Metrics:** pixel accuracy, mean IoU and per-class IoU in `runs/terrain/metrics.json`; `runs/terrain/preview.png` shows image, expert label and prediction side by side. Check the big rock IoU separately, because pixel accuracy can look good while a rare class fails.
- The download is slow on purpose, to respect Zenodo's rate limit.
- Training is the heaviest of the three on CPU. Try `--epochs 5` first.

## 3. Spacecraft anomaly detection

An LSTM learns to predict each telemetry channel from its recent past. Where the prediction error stays unusually high, the interval is flagged.

```powershell
python -m spaceml.anomaly.download
```

```powershell
python -m spaceml.anomaly.train --channels P-1 E-1 T-1
```

```powershell
python -m spaceml.anomaly.train
```

- **Training:** one model per channel (81 channels in the label file), on the training series, which the authors treat as normal behaviour.
- **Threshold:** a simplified form of the nonparametric dynamic thresholding of [Hundman et al. (2018)](https://arxiv.org/abs/1802.04431), chosen without looking at labels. It is applied to a whole test series at once, so it is an offline detector, not a real-time one. The first 100 test steps of each channel only serve as history and are never flagged.
- **Metrics:** sequence-level precision, recall and F1, as in the paper: a labelled anomaly counts as caught if any flagged interval overlaps it. Saved to `runs/anomaly/metrics.json` and `channels.csv`. This scoring is lenient, and numbers are not comparable with papers that use point-wise or point-adjusted F1.
- **Limits:** forecasting models can follow a slow drift and miss it. Values are anonymised and pre-scaled to [-1, 1] using test-set ranges.
- Running all channels takes much longer than the three-channel trial.

## Tests

```powershell
python -m pytest -q
```

The tests use synthetic inputs and need no downloads. They check shapes, preprocessing, the detector and zip extraction, not model quality.

## Layout

```
spaceml/
  common.py            paths, downloads, seeding
  exoplanet/           download, preprocess, model, train
  terrain/             download, model, train
  anomaly/             download, model, detect, train
tests/test_smoke.py
setup.ps1
```

## Résumé lines

Use these once you have trained the model and can explain it. Add your measured number to each.

- Built a 1D CNN that classifies transit signals in NASA Kepler light curves, separating confirmed planets from false positives such as eclipsing binaries (test average precision: __).
- Built a terrain segmentation model on NASA JPL's AI4Mars dataset, labelling Curiosity images as soil, bedrock, sand or big rock (test mean IoU: __).
- Built an LSTM anomaly detector on NASA SMAP and Curiosity telemetry, evaluated against expert-labelled anomalies (sequence-level F1: __).

## Credits

- Swan et al., *AI4MARS: A Dataset for Terrain-Aware Autonomous Driving on Mars*, CVPR Workshops 2021.
- Hundman et al., *Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding*, KDD 2018.
- Shallue & Vanderburg, *Identifying Exoplanets with Deep Learning*, AJ 2018.
- This research uses the NASA Exoplanet Archive, operated by Caltech under contract with NASA, and data from the Kepler mission obtained from MAST.
